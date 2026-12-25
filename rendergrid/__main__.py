"""Command-line entry point. Planning, verification and recovery need no GPU."""
import argparse
import json
import math
import sys
from pathlib import Path

from . import __version__


def csv_int(text):
    try:
        vals = [int(x) for x in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not vals or any(x < 0 for x in vals) or len(vals) != len(set(vals)):
        raise argparse.ArgumentTypeError("indices/counts must be nonnegative and distinct")
    return vals


def weight_list(text):
    try:
        rates = [float(x) for x in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("weights must be positive numbers separated by commas") from exc
    if not rates or any(not math.isfinite(x) or x <= 0 for x in rates):
        raise argparse.ArgumentTypeError("weights must be finite and greater than zero")
    return rates


def load(path):
    with Path(path).open(encoding="utf-8-sig") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise ValueError("plan must be a JSON object")
    return data


def dump(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=True))


def load_at(args):
    plan = load(args.plan)
    for key in ("scene", "output"):
        if getattr(args, key, None) is not None:
            plan[key] = str(Path(getattr(args, key)).expanduser().resolve())
    return plan


def add_blender(p):
    p.add_argument("--blender", default="blender", help="Blender executable or path")


def add_plan(p):
    p.add_argument("plan", type=Path, help="master or node JSON plan")


def add_rebase(p):
    p.add_argument("--scene", type=Path, help="same packed .blend at this node's path")
    p.add_argument("--output", type=Path, help="override frame directory on this node")


def make_parser():
    p = argparse.ArgumentParser(prog="astra-rendergrid", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="cmd", required=True)
    probe = s.add_parser("probe", help="enumerate Blender/Cycles devices without rendering")
    add_blender(probe)
    pl = s.add_parser("plan", help="write a master JSON plan; existing plans are not overwritten")
    pl.add_argument("scene", type=Path)
    pl.add_argument("plan", type=Path, help="new master JSON path")
    pl.add_argument("--output", type=Path, required=True, help="frame directory")
    pl.add_argument("--start", type=int, required=True)
    pl.add_argument("--end", type=int, required=True, help="last input frame interval, inclusive")
    pl.add_argument("--source-fps", default="24", help="positive integer, decimal or rational rate (e.g. 24000/1001)")
    pl.add_argument("--target-fps", default="24", help="positive integer, decimal or rational rate (e.g. 24000/1001)")
    pl.add_argument("--width", type=int, default=1920)
    pl.add_argument("--height", type=int, default=1080)
    pl.add_argument("--samples", type=int, default=64)
    pl.add_argument("--noise-threshold", type=float)
    pl.add_argument("--backend", choices=("OPTIX", "CUDA", "CPU"), default="OPTIX", type=str.upper)
    sp = s.add_parser("split", help="write disjoint JSON jobs for offline node transfer")
    add_plan(sp)
    sp.add_argument("directory", type=Path)
    sp.add_argument("--nodes", type=int, required=True)
    sp.add_argument("--weights", type=weight_list, metavar="1,2,4", help="optional relative throughput, one positive rate per node")
    sp.add_argument("--only-pending", action="store_true", help="redispatch only missing or invalid frames from the master output directory")
    b = s.add_parser("benchmark", help="measure a real subset at different worker counts")
    r = s.add_parser("render", help="resume a master or node job")
    for cmd in (b, r):
        add_plan(cmd)
        add_rebase(cmd)
        add_blender(cmd)
        cmd.add_argument("--devices", type=csv_int, metavar="0,1", help="GPU indices, as listed by probe for the selected backend")
    b.add_argument("--concurrencies", type=csv_int, default=[1, 2], help="workers per GPU to measure")
    b.add_argument("--frames", type=int, default=6, help="number of sampled timeline frames")
    r.add_argument("--workers-per-device", type=int, default=1)
    v = s.add_parser("verify", help="validate frame pairs; nonzero exit if incomplete")
    add_plan(v)
    v.add_argument("--directory", type=Path, help="inspect a different frame directory")
    j = s.add_parser("join", help="merge frame directories, then optionally encode a silent MP4")
    add_plan(j)
    j.add_argument("sources", type=Path, nargs="*", help="returned frame directories (not JSON files)")
    j.add_argument("--video", type=Path, help="destination MP4; requires FFmpeg + ffprobe")
    j.add_argument("--ffmpeg", default="ffmpeg")
    return p


def main(argv=None):
    p = make_parser()
    args = p.parse_args(argv)
    try:
        if args.cmd == "probe":
            from .gpu import probe
            result = probe(args.blender)
            dump(result)
            return 0 if result["available"] else 1
        from . import scheduler as sc
        if args.cmd == "plan":
            plan = sc.make_plan(str(args.scene.resolve()), str(args.output.resolve()),
                                args.start, args.end, args.source_fps, args.target_fps,
                                args.width, args.height, args.samples, args.backend, args.noise_threshold)
            payload = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            with args.plan.open("x", encoding="utf-8") as fp:
                fp.write(payload)
            dump({"plan": str(args.plan), "frames": len(plan["frames"])})
        elif args.cmd == "split":
            if args.weights is not None and len(args.weights) != args.nodes:
                raise ValueError("supply exactly one weight per node")
            result = sc.write_jobs(load(args.plan), args.directory, args.nodes, args.weights, args.only_pending)
            dump({"jobs": [str(x) for x in result]})
        elif args.cmd == "render":
            result = sc.run_plan(load_at(args), args.blender, args.devices, args.workers_per_device)
            dump(result)
            return 0 if result.get("ok", True) else 1
        elif args.cmd == "benchmark":
            if 0 in args.concurrencies:
                raise ValueError("concurrency must be positive")
            result = sc.benchmark(load_at(args), args.blender, args.devices, args.concurrencies, args.frames)
            dump(result)
            return 0 if result.get("ok", True) else 1
        elif args.cmd == "verify":
            result = sc.verify(load(args.plan), args.directory)
            dump(result)
            return 0 if result["ok"] else 1
        elif args.cmd == "join":
            plan = load(args.plan)
            result = sc.merge(plan, args.sources) if args.sources else sc.verify(plan)
            if not result.get("ok", False):
                dump(result)
                return 1
            if args.video is not None:
                result["video"] = str(sc.encode(plan, args.video, args.ffmpeg))
            dump(result)
    except Exception as exc:
        print(f"rendergrid: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
