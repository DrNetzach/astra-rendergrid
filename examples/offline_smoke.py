"""Exercise the public CLI without installing or launching Blender. No GPU claims."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cli(*args, good=True):
    r = subprocess.run([sys.executable, "-B", "-m", "rendergrid", *map(str, args)],
                       cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=45)
    if (r.returncode == 0) != good:
        raise RuntimeError(f"{args[0]} returned {r.returncode}: {r.stdout} {r.stderr}")
    return r.stdout


def smoke():
    with tempfile.TemporaryDirectory(prefix="rg-cli-") as scratch:
        d = Path(scratch)
        scene, plan, output = d / "fixture.blend", d / "master.json", d / "frames"
        # Not a Blender file: planning fingerprints bytes and does not parse scenes.
        scene.write_bytes(b"offline planner fixture; not renderable")
        args = ("plan", scene, plan, "--output", output, "--start", 1, "--end", 3,
                "--source-fps", 24, "--target-fps", 48, "--width", 128, "--height", 72)
        cli("--help")
        assert json.loads(cli(*args))["frames"] == 6
        content = plan.read_bytes()
        assert len(json.loads(content)["frames"]) == 6
        cli(*args, good=False)
        assert plan.read_bytes() == content
        jobs = json.loads(cli("split", plan, d / "jobs", "--nodes", 2))["jobs"]
        assigned = [x["id"] for path in jobs for x in json.loads(Path(path).read_bytes())["frames"]]
        assert len(assigned) == len(set(assigned)) == 6
        weighted = json.loads(cli("split", plan, d / "weighted", "--nodes", 2, "--weights", "1,2"))["jobs"]
        group = [json.loads(Path(x).read_bytes())["frames"] for x in weighted]
        assert len(group[0]) < len(group[1]) and {f["id"] for g in group for f in g} == set(assigned)
        cli("split", plan, d / "badweights", "--nodes", 2, "--weights", "1", good=False)
        assert not json.loads(cli("verify", plan, good=False))["ok"]
        cli("join", plan, "--video", d / "not-created.mp4", good=False)
        assert not (d / "not-created.mp4").exists()
        probe = json.loads(cli("probe", "--blender", d / "no-such-blender", good=False))
        assert not probe["available"]
    print("CLI smoke: help, plan, immutable plan file, split, missing-frame refusal, probe failure OK")


if __name__ == "__main__":
    smoke()
