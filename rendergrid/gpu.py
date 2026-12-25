"""Read-only local Cycles device discovery (not an OptiX render benchmark)."""
import json
import shutil
import subprocess

_MARK = "RENDERGRID_DEVICES="
_PROBE = """
import bpy, json
pref = bpy.context.preferences.addons['cycles'].preferences
items, errors = [], {}
for backend in ('OPTIX', 'CUDA'):
    try:
        pref.compute_device_type = backend
        pref.refresh_devices()
        matching = [d for d in pref.devices if d.type == backend]
        items.extend(dict(backend=backend,index=i,name=d.name) for i,d in enumerate(matching))
    except (TypeError, RuntimeError, ValueError) as e:
        errors[backend] = str(e)
print('RENDERGRID_DEVICES=' + json.dumps(dict(blender_version=bpy.app.version_string,
      devices=items,backend_errors=errors)), flush=True)
"""


def probe(blender: str) -> dict:
    """Report discoverable devices. 'available' refers to the probe, not GPU proof."""
    base = dict(available=False, render_verified=False, blender_version=None, devices=[])
    binary = shutil.which(blender)
    if not binary:
        return dict(base, error="Blender executable not found")
    try:
        proc = subprocess.run([binary, "--background", "--factory-startup",
                               "--disable-autoexec", "--python-exit-code", "1",
                               "--python-expr", _PROBE],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=90, check=False)
        if proc.returncode:
            return dict(base, error=f"Blender device probe exited with code {proc.returncode}")
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_MARK):
                result = json.loads(line[len(_MARK):])
                if (not isinstance(result.get("blender_version"), str)
                        or not isinstance(result.get("devices"), list)):
                    break
                return {**base, **result, "available": True}
        return dict(base, error="Blender returned no valid device report")
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return dict(base, error=type(exc).__name__ + ": device probe failed")
