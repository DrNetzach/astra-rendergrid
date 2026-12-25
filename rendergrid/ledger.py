"""Inspect frame receipts and merge disconnected render nodes without overwriting evidence."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import zlib

FINGERPRINT_FIELDS = ("scene_sha256", "width", "height", "samples", "backend", "noise_threshold")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
ARTIFACT = re.compile(r"([0-9]+)\.(png|json)\Z", re.I)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_digest(plan):
    fields = {k: plan[k] for k in FINGERPRINT_FIELDS}
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate(plan):
    """Validate the portable manifest before using values as filenames or subprocess args."""
    if not isinstance(plan, dict):
        raise ValueError("expected a JSON object")
    if type(plan.get("schema_version")) is not int or plan["schema_version"] != 1:
        raise ValueError("unsupported manifest schema_version")
    for key in ("start", "end"):
        if type(plan.get(key)) is not int or abs(plan[key]) > 1048574:
            raise ValueError(f"invalid source interval {key}")
    if plan["end"] < plan["start"]:
        raise ValueError("invalid source frame interval")
    try:
        source, target = Fraction(str(plan["source_fps"])), Fraction(str(plan["target_fps"]))
        if source <= 0 or target <= 0:
            raise ValueError
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid source/target frame rate") from exc
    for key in ("scene", "output"):
        if not isinstance(plan.get(key), str) or not plan[key]:
            raise ValueError(f"missing {key}")
    for key, low, high in (("width", 4, 65536), ("height", 4, 65536), ("samples", 1, 2**24)):
        if type(plan.get(key)) is not int or not low <= plan[key] <= high:
            raise ValueError(f"invalid {key}")
    threshold = plan.get("noise_threshold")
    if threshold is not None and (type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("invalid noise_threshold")
    if plan.get("backend") not in {"CPU", "CUDA", "OPTIX"}:
        raise ValueError("unsupported backend")
    if not DIGEST.fullmatch(str(plan.get("scene_sha256", ""))) or plan.get("config_sha256") != config_digest(plan):
        raise ValueError("manifest config_sha256 does not match scene/settings")
    if not isinstance(plan.get("frames"), list) or not plan["frames"]:
        raise ValueError("expected a nonempty frame list")
    frames = {}
    for entry in plan["frames"]:
        if not isinstance(entry, dict):
            raise ValueError("invalid frame entry")
        i, time = entry.get("id"), entry.get("frame")
        if type(i) is not int or not 0 <= i <= 999999 or i in frames:
            raise ValueError(f"duplicate or out-of-range frame id: {i!r}")
        if type(time) not in (float, int) or not math.isfinite(time):
            raise ValueError(f"invalid source frame at {i}")
        sample = plan["start"] + i * source / target
        if sample >= plan["end"] + 1 or abs(time) > 1048574 or time != float(sample):
            raise ValueError(f"source frame disagrees with manifest interval/rate at id {i}")
        frames[i] = time
    return frames


def _png_info(path):
    """Compute SHA and inspect chunk boundaries/CRCs in one bounded-memory pass."""
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        def read(n):
            data = stream.read(n)
            if len(data) != n:
                raise ValueError("truncated PNG")
            sha.update(data)
            return data
        if read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("bad PNG signature")
        size, saw_pixels = None, False
        while True:
            n, kind = struct.unpack(">I4s", read(8))
            if size is None and kind != b"IHDR":
                raise ValueError("missing PNG header")
            crc = zlib.crc32(kind)
            if kind == b"IHDR":
                if size is not None or n != 13:
                    raise ValueError("invalid PNG header")
                data = read(n)
                size = struct.unpack(">II", data[:8])
                crc = zlib.crc32(data, crc)
            else:
                if kind == b"IDAT" and n:
                    saw_pixels = True
                left = n
                while left:
                    count = min(left, 1024 * 1024)
                    crc = zlib.crc32(read(count), crc)
                    left -= count
            if struct.unpack(">I", read(4))[0] != crc:
                raise ValueError("PNG chunk CRC mismatch")
            if kind == b"IEND":
                if n or not saw_pixels or stream.read(1):
                    raise ValueError("invalid PNG end or no image data")
                return size, sha.hexdigest()


def check_pair(plan, i, time, png, receipt):
    if png.is_symlink() or receipt.is_symlink() or not png.is_file() or not receipt.is_file():
        raise ValueError("regular PNG and JSON receipt required")
    if receipt.stat().st_size > 1024 * 1024:
        raise ValueError("oversized receipt")
    meta = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("receipt must be an object")
    if type(meta.get("id")) is not int or meta["id"] != i or type(meta.get("frame")) not in (float, int) or meta["frame"] != time:
        raise ValueError("wrong output id or source time")
    for key in ("width", "height", "backend", "config_sha256", "scene_sha256"):
        if meta.get(key) != plan[key] or (key in ("width", "height") and type(meta[key]) is not int):
            raise ValueError(f"wrong receipt {key}")
    size, digest = _png_info(png)
    if size != (plan["width"], plan["height"]) or digest != meta.get("sha256"):
        raise ValueError("wrong PNG dimensions or SHA-256")
    version = meta.get("blender_version")
    if not isinstance(version, str) or not version.strip() or len(version) > 256:
        raise ValueError("missing Blender version")
    return digest, version


def _scan(plan, folder):
    frames = validate(plan)
    if folder.exists() and not folder.is_dir():
        raise ValueError("expected a frame directory")
    names, unexpected = set(), []
    for f in folder.iterdir() if folder.is_dir() else ():
        match = ARTIFACT.fullmatch(f.name)
        if not match:
            continue
        n = match.group(1)
        i = int(n) if len(n) <= 9 else -1
        if i not in frames or f.name not in {f"{i:06}.png", f"{i:06}.json"}:
            unexpected.append(f.name)
        else:
            names.add(i)
    valid, invalid, versions = {}, {}, set()
    for i in sorted(names):
        try:
            valid[i], version = check_pair(plan, i, frames[i], folder / f"{i:06}.png", folder / f"{i:06}.json")
            versions.add(version)
        except (OSError, ValueError) as exc:
            invalid[str(i)] = str(exc)
    return valid, invalid, sorted(unexpected), sorted(frames.keys() - names), versions


def verify(plan, directory=None):
    valid, invalid, unexpected, missing, versions = _scan(plan, Path(directory or plan["output"]))
    return dict(ok=not (invalid or unexpected or missing or len(versions) > 1), blender_versions=sorted(versions), valid=sorted(valid), missing=missing,
                invalid=invalid, unexpected=unexpected)


@contextmanager
def output_lock(directory):
    """Serialize local writers. The empty marker is reusable after crashes; OS owns lock."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / ".rendergrid.lock"
    if marker.is_symlink():
        raise ValueError("refusing symlink lock")
    with marker.open("a+b") as mutex:
        mutex.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(mutex.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("frame directory is already in use") from exc
        yield


def install_new(source, destination):
    """Hardlink a fully staged sibling file atomically; never replace an existing file."""
    try:
        os.link(source, destination)
    except FileExistsError:
        raise
    except OSError:
        if os.name == "nt":  # Windows rename refuses an existing destination.
            os.rename(source, destination)
        else:
            raise OSError("destination filesystem must allow same-volume hardlinks")


def merge(plan, sources):
    """Two-pass ingestion: reject conflicts before installing anything; identical extras are idempotent."""
    frames = validate(plan)
    out = Path(plan["output"])
    with output_lock(out):
        existing, bad, unexpected, _, versions = _scan(plan, out)
        if bad or unexpected or len(versions) > 1:
            raise ValueError(f"invalid destination (check Blender versions): {bad}, unexpected={unexpected}")
        known, additions = dict(existing), {}
        for raw in sources:
            src = Path(raw)
            if not src.is_dir():
                raise FileNotFoundError(src)
            valid, bad, unexpected, _, src_versions = _scan(plan, src)
            versions.update(src_versions)
            if len(versions) > 1:
                raise ValueError(f"inconsistent Blender versions: {sorted(versions)}")
            if bad or unexpected:
                raise ValueError(f"invalid source: {bad}, unexpected={unexpected}")
            for i, digest in valid.items():
                if i in known and known[i] != digest:
                    raise ValueError(f"conflicting verified outputs at id {i}")
                if i not in known:
                    known[i], additions[i] = digest, src
        with tempfile.TemporaryDirectory(dir=out, prefix=".ingest-") as temp:
            p, r = Path(temp) / "frame.png", Path(temp) / "receipt.json"
            for i, src in sorted(additions.items()):
                png, rec = f"{i:06}.png", f"{i:06}.json"
                shutil.copyfile(src / png, p)
                shutil.copyfile(src / rec, r)
                digest, version = check_pair(plan, i, frames[i], p, r)
                if digest != known[i] or version not in versions:
                    raise ValueError(f"source changed during import: {i}")
                install_new(p, out / png)
                try:
                    install_new(r, out / rec)
                except BaseException:
                    (out / png).unlink()
                    raise
                p.unlink(missing_ok=True)
                r.unlink(missing_ok=True)
        return dict(verify(plan), imported=len(additions))
