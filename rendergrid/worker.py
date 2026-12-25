"""Blender/Cycles frame worker. Run from Blender, not from system Python.

blender --disable-autoexec -b demo.blend --python-exit-code 1 -P worker.py -- --job job.json
Only use trusted scenes. Use packed, single-view scenes without external output nodes.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import uuid
import zlib


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Invalid {name}: expected an integer in [{low}, {high}]")
    return value


def absolute(value, label):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    return Path(value).resolve()


def validate(raw):
    """Validate before touching outputs or selecting devices."""
    scene = absolute(raw["scene"], "scene")
    out = absolute(raw["output"], "output")
    if not scene.is_file():
        raise ValueError("scene must exist")
    backend = raw.get("backend", "OPTIX")
    if backend not in ("OPTIX", "CUDA", "CPU"):
        raise ValueError("backend must be OPTIX, CUDA or explicit CPU")
    device = raw.get("device")
    if device is not None:
        integer(device, "device", 0, 4095)
        if backend == "CPU":
            raise ValueError("CPU jobs do not take a GPU device index")
    noise = raw.get("noise_threshold")
    if noise is not None:
        if type(noise) not in (int, float) or not 0 <= noise <= 1:
            raise ValueError("noise_threshold must be a number in [0, 1]")
        noise = float(noise)
    frames = raw["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError("Provide a non-empty frames array")
    seen = set()
    for entry in frames:
        frame_id = integer(entry["id"], "id", 0, 2**63 - 1)
        frame = entry["frame"]
        if frame_id in seen:
            raise ValueError(f"Duplicate output ID: {frame_id}")
        if type(frame) not in (int, float) or not -1048574 <= frame <= 1048574:
            raise ValueError("frame exceeds Blender range or is not finite")
        seen.add(frame_id)
    cfg = dict(scene_sha256=digest(scene),
               width=integer(raw["width"], "width", 4, 65536),
               height=integer(raw["height"], "height", 4, 65536),
               samples=integer(raw["samples"], "samples", 1, 2**24),
               backend=backend, noise_threshold=noise)
    cfg["config_sha256"] = hashlib.sha256(json.dumps(
        cfg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    for key in ("scene_sha256", "config_sha256"):
        if key in raw and raw[key] != cfg[key]:
            raise ValueError(f"{key} does not match the local job; refusing output")
    return scene, out, frames, device, cfg


def select_device(bpy, scene, backend, index):
    scene.render.engine = "CYCLES"
    if backend == "CPU":
        scene.cycles.device = "CPU"
        return {"name": "CPU", "index": None, "backend": "CPU"}
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = backend
        prefs.refresh_devices()
    except (TypeError, RuntimeError) as exc:
        raise RuntimeError(f"Cycles backend {backend} is not available") from exc
    candidates = [d for d in prefs.devices if d.type == backend]
    index = 0 if index is None else index
    if not 0 <= index < len(candidates):
        raise RuntimeError(f"No {backend} device at index {index}; refusing CPU fallback")
    chosen = candidates[index]
    for d in prefs.devices:
        d.use = d.type == backend and d.id == chosen.id
    if sum(bool(d.use) for d in prefs.devices) != 1 or not chosen.use:
        raise RuntimeError("Could not exclusively select one render device")
    scene.cycles.device = "GPU"
    return {"name": str(chosen.name), "index": index, "backend": backend}


def png_size(path):
    """Validate the container, every chunk checksum, dimensions and a final IEND."""
    with path.open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Not a PNG")
        size = None
        has_data = False
        while True:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError("Truncated PNG")
            n, kind = struct.unpack(">I4s", header)
            if size is None and (kind != b"IHDR" or n != 13):
                raise ValueError("Missing PNG IHDR")
            if kind == b"IEND" and n:
                raise ValueError("Invalid PNG IEND")
            crc = zlib.crc32(kind)
            left = n
            while left:
                block = stream.read(min(left, 1024 * 1024))
                if not block:
                    raise ValueError("Truncated PNG chunk")
                if kind == b"IHDR" and size is None:
                    size = struct.unpack(">II", block[:8])
                left -= len(block)
                crc = zlib.crc32(block, crc)
            if stream.read(4) != struct.pack(">I", crc):
                raise ValueError("PNG chunk checksum mismatch")
            if kind == b"IDAT" and n:
                has_data = True
            if kind == b"IEND":
                if not has_data or stream.read(1):
                    raise ValueError("Incomplete or malformed PNG")
                return size


@contextmanager
def slot_lock(path):
    """OS lock released on process death; never unlink a lock another process may hold."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"x")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as err:
                raise RuntimeError("Another worker owns this output slot; retry later") from err
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                raise RuntimeError("Another worker owns this output slot; retry later") from err
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def record(path):
    with path.open(encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("Invalid receipt")
    return obj


def match_pair(img, meta, expected):
    if any(meta.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Output ID belongs to a different job; use a new output folder")
    if not img.is_file():
        return False
    try:
        return (png_size(img) == (meta["width"], meta["height"])
                and digest(img) == meta.get("sha256"))
    except (ValueError, struct.error):
        return False


def atomic_json(path, data):
    tmp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, allow_nan=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def emit_frame(out, state, entry, cfg, version, device, render):
    """Publish PNG then receipt; a pending receipt repairs an interrupted publish."""
    stem = f"{entry['id']:06d}"
    image, receipt = out / (stem + ".png"), out / (stem + ".json")
    pending = state / (stem + ".pending")
    expected = dict(cfg, id=entry["id"], frame=entry["frame"], blender_version=version)
    with slot_lock(state / (stem + ".lock")):
        if receipt.exists() and match_pair(image, record(receipt), expected):
            pending.unlink(missing_ok=True)
            return "skipped"
        if pending.exists():
            partial = record(pending)
            if match_pair(image, partial, expected):
                os.replace(pending, receipt)
                return "recovered"
        elif image.exists() and not receipt.exists():
            raise RuntimeError("Unowned PNG without receipt; move it before retrying")
        tmp = out / ("." + uuid.uuid4().hex + ".tmp.png")
        try:
            begin = time.monotonic()
            render(entry["frame"], tmp)
            elapsed = time.monotonic() - begin
            if png_size(tmp) != (cfg["width"], cfg["height"]):
                raise ValueError("Rendered dimensions differ from job")
            meta = dict(expected, sha256=digest(tmp), device=device,
                        elapsed_seconds=round(elapsed, 6), bytes=tmp.stat().st_size)
            atomic_json(pending, meta)
            os.replace(tmp, image)
            os.replace(pending, receipt)
            return "rendered"
        finally:
            tmp.unlink(missing_ok=True)


def run(raw, bpy):
    source, out, frames, index, cfg = validate(raw)
    required = raw.get("required_blender_version")
    if required is not None and required != bpy.app.version_string:
        raise ValueError("Blender version differs from earlier verified frames")
    if not bpy.data.filepath or Path(bpy.data.filepath).resolve() != source:
        raise ValueError("Loaded .blend does not match job.scene")
    scene = bpy.context.scene
    if scene.render.use_multiview:
        raise ValueError("Multi-view output is unsupported")
    device = select_device(bpy, scene, cfg["backend"], index)
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = cfg["width"]
    scene.render.resolution_y = cfg["height"]
    scene.render.use_border = False
    scene.render.use_file_extension = True
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.cycles.samples = cfg["samples"]
    if cfg["noise_threshold"] is not None:
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = cfg["noise_threshold"]
    state = out / ".rendergrid"
    state.mkdir(parents=True, exist_ok=True)

    def render(value, tmp):
        frame = math.floor(value)
        scene.frame_set(frame, subframe=value - frame)
        scene.render.filepath = str(tmp)
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result:
            raise RuntimeError("Blender did not finish rendering")

    for entry in frames:
        status = emit_frame(out, state, entry, cfg, bpy.app.version_string, device, render)
        print(f"rendergrid frame={entry['id']} status={status}", flush=True)


def main(argv=None):
    import bpy
    args = sys.argv[sys.argv.index("--") + 1:] if argv is None else argv
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job", required=True)
    with Path(cli.parse_args(args).job).open(encoding="utf-8-sig") as stream:
        run(json.load(stream), bpy)


if __name__ == "__main__":
    main()
