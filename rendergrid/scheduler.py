"""Portable frame plans, local Blender scheduling, measured concurrency and lossless receipt imports."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import heapq
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from .ledger import config_digest, file_digest, install_new, merge, output_lock, validate, verify

WORKER = Path(__file__).with_name("worker.py")


def _fps(value):
    try:
        rate = Fraction(str(value))
        if rate <= 0:
            raise ValueError
        return rate
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid frame rate: {value!r}") from exc


def _count(n, label, limit=1_000_000):
    if type(n) is not int or not 1 <= n <= limit:
        raise ValueError(f"{label} must be an integer in 1..{limit}")
    return n


def make_plan(scene, output, start, end, source_fps=24, target_fps=24, width=1920, height=1080,
              samples=64, backend="OPTIX", noise_threshold=None):
    """Sample [start,end+1) in source frames, never dropping the last frame's duration.

    For a non-integral target frame count, include each output sample whose timestamp
    precedes the source end. The final playback duration then rounds up by <1 output frame.
    """
    if type(start) is not int or type(end) is not int or end < start:
        raise ValueError("start/end must be ordered integer source frame numbers")
    source, target = _fps(source_fps), _fps(target_fps)
    duration = (end - start + 1) * target / source
    n = _count(-(-duration.numerator // duration.denominator), "output frame count")
    blend = Path(scene).expanduser().resolve(strict=True)
    if not blend.is_file():
        raise ValueError("scene is not a file")
    if noise_threshold is not None:
        if type(noise_threshold) not in (int, float):
            raise ValueError("expected a numeric noise threshold")
        noise_threshold = float(noise_threshold)
    plan = dict(schema_version=1, scene=str(blend), output=str(Path(output).expanduser().resolve()),
                source_fps=str(source), target_fps=str(target), start=start, end=end, width=width, height=height,
                samples=samples, backend=str(backend).upper(), noise_threshold=noise_threshold,
                scene_sha256=file_digest(blend), frames=[{"id": i, "frame": float(start + i * source / target)} for i in range(n)])
    plan["config_sha256"] = config_digest(plan)
    validate(plan)
    return plan


def split_plan(plan, nodes, weights=None):
    """Disjoint, interleaved nodes; optional weights are measured throughput, not memory sizes."""
    validate(plan)
    nodes = _count(nodes, "nodes", 1024)
    frames = sorted(plan["frames"], key=lambda e: e["id"])
    n, slots = len(frames), min(nodes, len(frames))
    if weights is None:
        return [dict(plan, node_index=i, frames=frames[i::slots]) for i in range(slots)]
    weights = list(weights)
    if len(weights) != nodes:
        raise ValueError("one positive measured throughput weight required per node")
    try:
        ws = [Fraction(str(w)) for w in weights]
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("throughput weights must be finite positive numbers") from exc
    if any(w <= 0 for w in ws):
        raise ValueError("throughput weights must be positive")
    active = sorted(range(nodes), key=lambda i: (-ws[i], i))[:slots]
    total = sum(ws[i] for i in active)
    ideal = {i: n * ws[i] / total for i in active}
    quota = {i: max(1, int(ideal[i])) for i in active}
    # Integer apportionment near exact throughput ratios, at least one frame per active node.
    delta = n - sum(quota.values())
    for _ in range(abs(delta)):
        if delta > 0:
            i = max(active, key=lambda i: (ideal[i] - quota[i], -i))
            quota[i] += 1
        else:
            i = max((i for i in active if quota[i] > 1), key=lambda i: (quota[i] - ideal[i], -i))
            quota[i] -= 1
    # Mix early and late frames on each device instead of assigning long contiguous shots.
    heap = [(0.5 / quota[i], i, 0) for i in active]
    heapq.heapify(heap)
    groups = {i: [] for i in active}
    for frame in frames:
        _, i, j = heapq.heappop(heap)
        groups[i].append(frame)
        if j + 1 < quota[i]:
            heapq.heappush(heap, ((j + 1.5) / quota[i], i, j + 1))
    return [dict(plan, node_index=i, frames=groups[i]) for i in sorted(active)]


def _dump(obj, path):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def write_jobs(plan, directory, nodes, weights=None, only_pending=False):
    """Emit standalone node-001.json etc.; never overwrite another set of manifests."""
    if only_pending:
        report = verify(plan)
        if report["unexpected"] or len(report["blender_versions"]) > 1:
            raise ValueError("inspect unexpected frames or mixed Blender versions before redistributing")
        done = set(report["valid"])
        pending = [f for f in plan["frames"] if f["id"] not in done]
        if not pending:
            return []
        plan = dict(plan, frames=pending)
        if report["blender_versions"]:
            plan["required_blender_version"] = report["blender_versions"][0]
    shards = split_plan(plan, nodes, weights)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / ("node-%03d.json" % (job["node_index"]+1)) for job in shards]
    if any(path.exists() for path in paths):
        raise FileExistsError("node manifests already exist")
    for shard, path in zip(shards, paths):
        _dump(shard, path)
    return paths


def _devices(plan, devices, count):
    _count(count, "workers_per_device", 64)
    devs = list(devices) if devices is not None else [plan.get("device")]
    if not devs:
        raise ValueError("empty device list")
    if any(d is not None and (type(d) is not int or d < 0) for d in devs):
        raise ValueError("device IDs must be nonnegative integers")
    if len(set(devs)) != len(devs) or (None in devs and len(devs) != 1):
        raise ValueError("duplicate or ambiguous device allocation")
    if plan["backend"] == "CPU" and devs != [None]:
        raise ValueError("a CPU job cannot select a GPU")
    _count(len(devs) * count, "total worker slots", 256)
    # Every GPU gets its first slot before any GPU gets its second.
    return devs * count


def _execute(blender, manifest, job):
    argv = [str(blender), "--disable-autoexec", "-b", job["scene"], "--python-exit-code", "1", "-P",
            str(WORKER.resolve()), "--", "--job", str(manifest.resolve())]
    t0 = time.perf_counter()
    # Stream Blender output directly rather than accumulating potentially huge logs in RAM.
    completed = subprocess.run(argv, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Blender worker {manifest.stem} failed (exit {completed.returncode}); rerun to resume")
    return dict(device=job.get("device"), frames=len(job["frames"]), elapsed_seconds=time.perf_counter() - t0)


def run_plan(plan, blender="blender", devices=None, workers_per_device=1):
    """Read back receipts before/after; let workers repair only missing or invalid pairs."""
    validate(plan)
    slots = _devices(plan, devices, workers_per_device)
    if not Path(plan["scene"]).is_absolute() or not Path(plan["output"]).is_absolute():
        raise ValueError("set scene/output to absolute paths on this node")
    if file_digest(plan["scene"]) != plan["scene_sha256"]:
        raise ValueError("scene bytes differ from manifest")
    start_time = time.perf_counter()
    with output_lock(Path(plan["output"])):
        before = verify(plan)
        if len(before["blender_versions"]) > 1:
            raise ValueError("multiple Blender versions already present; use a fresh output directory")
        if before["unexpected"]:
            raise ValueError(f"unexpected/duplicate frames in output: {before['unexpected']}")
        done = set(before["valid"])
        remaining = [entry for entry in plan["frames"] if entry["id"] not in done]
        stats = []
        if remaining:
            shards = split_plan(dict(plan, frames=remaining), len(slots))
            with tempfile.TemporaryDirectory(prefix="rendergrid-jobs-") as temp:
                with ThreadPoolExecutor(max_workers=len(shards)) as executor:
                    futures = []
                    for i, (shard, device) in enumerate(zip(shards, slots)):
                        if before["blender_versions"]:
                            shard["required_blender_version"] = before["blender_versions"][0]
                        if device is not None:
                            shard["device"] = device
                        else:
                            shard.pop("device", None)
                        manifest = Path(temp) / f"worker-{i:03}.json"
                        _dump(shard, manifest)
                        futures.append(executor.submit(_execute, blender, manifest, shard))
                    stats = [f.result() for f in futures]
            after = verify(plan)
            if not after["ok"]:
                raise RuntimeError(f"worker returned without valid output: missing={after['missing'][:20]}, "
                                   f"invalid={list(after['invalid'].items())[:8]}, unexpected={after['unexpected'][:10]}")
        return dict(ok=True, rendered=len(remaining), skipped=len(done), workers=stats,
                    elapsed_seconds=time.perf_counter() - start_time)


def benchmark(plan, blender="blender", devices=None, concurrencies=(1, 2), frame_count=6):
    """Use the same evenly spaced, freshly rendered frames per trial, never VRAM as a speed metric."""
    validate(plan)
    options = list(dict.fromkeys(concurrencies))
    if not options:
        raise ValueError("no benchmark concurrency levels")
    for value in options:
        _devices(plan, devices, value)
    frames = sorted(plan["frames"], key=lambda e: e["id"])
    n = min(_count(frame_count, "benchmark frame count"), len(frames))
    chosen = [frames[round(k * (len(frames)-1) / (n-1)) if n > 1 else len(frames)//2] for k in range(n)]
    trials = []
    for value in options:
        with tempfile.TemporaryDirectory(prefix="rendergrid-benchmark-") as directory:
            trial = dict(plan, frames=chosen, output=directory)
            t0 = time.perf_counter()
            try:
                stats = run_plan(trial, blender, devices, value)
            except (OSError, RuntimeError, ValueError) as exc:
                trials.append(dict(workers_per_device=value, ok=False, error=str(exc)))
                continue
            elapsed = time.perf_counter() - t0
            trials.append(dict(workers_per_device=value, actual_workers=len(stats["workers"]), ok=True,
                               frames=stats["rendered"], elapsed_seconds=elapsed, fps=stats["rendered"]/elapsed))
    passed = [t for t in trials if t["ok"]]
    winner = max(passed, key=lambda t: t["fps"]) if passed else None
    return dict(ok=bool(winner), recommendation=winner["workers_per_device"] if winner else None,
                sample_ids=[f["id"] for f in chosen], trials=trials,
                note="End-to-end short-run throughput, including startup and verification; not a full-render guarantee.")


def encode(plan, destination, ffmpeg="ffmpeg"):
    """Encode contiguous verified frames to a silent H.264 MP4; verify real output before publishing."""
    frames = validate(plan)
    ids = sorted(frames)
    if ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError("cannot encode a noncontiguous shard; merge frames against the full plan first")
    target = _fps(plan.get("target_fps"))
    count = (plan["end"] - plan["start"] + 1) * target / _fps(plan["source_fps"])
    if ids[0] != 0 or len(ids) != -(-count.numerator // count.denominator):
        raise ValueError("cannot encode a partial manifest; use the full timeline")
    if plan["width"] % 2 or plan["height"] % 2:
        raise ValueError("yuv420p output needs even width and height")
    dest = Path(destination).expanduser().resolve()
    if dest.suffix.lower() != ".mp4":
        raise ValueError("destination must end in .mp4")
    if dest.exists():
        raise FileExistsError(dest)
    executable = shutil.which(str(ffmpeg))
    if not executable:
        raise FileNotFoundError(f"FFmpeg not found: {ffmpeg}")
    probe_file = Path(executable).with_name("ffprobe" + Path(executable).suffix)
    probe = str(probe_file) if probe_file.is_file() else shutil.which("ffprobe")
    if not probe:
        raise FileNotFoundError("ffprobe is required for encoded-file verification")
    out = Path(plan["output"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(out), tempfile.TemporaryDirectory(prefix=".rendergrid-encode-", dir=dest.parent) as temp:
        status = verify(plan)
        if not status["ok"]:
            raise ValueError(f"frame validation failed: {len(status['missing'])} missing, {len(status['invalid'])} invalid, "
                             f"{len(status['unexpected'])} unexpected")
        scratch = Path(temp) / "verified.mp4"
        # image2 treats a percent sign literally only as %% (not as part of a directory pattern).
        pattern = str(out).replace("%", "%%") + "/%06d.png"
        args = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-framerate", str(target),
                "-start_number", str(ids[0]), "-i", pattern, "-frames:v", str(len(ids)), "-an", "-c:v", "libx264",
                "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(scratch)]
        subprocess.run(args, check=True)
        raw = subprocess.check_output([probe, "-v", "error", "-select_streams", "v:0", "-count_packets",
                                       "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_packets",
                                       "-of", "json", str(scratch)])
        streams = json.loads(raw)["streams"]
        if len(streams) != 1:
            raise RuntimeError("expected one encoded video stream")
        stream = streams[0]
        if (stream["codec_name"] != "h264" or int(stream["nb_read_packets"]) != len(ids)
                or (stream["width"], stream["height"]) != (plan["width"], plan["height"])
                or _fps(stream["avg_frame_rate"]) != target):
            raise RuntimeError("encoded stream does not match manifest")
        install_new(scratch, dest)
    return dest
