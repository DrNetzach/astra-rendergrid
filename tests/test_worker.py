"""No dependencies for unit tests; optional real Blender smoke uses a temp scene."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
import zlib

from rendergrid import gpu, worker


def png(width, height):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes((width + 1) * height)))
            + chunk(b"IEND", b""))


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.scene = self.base / "scene.blend"
        self.scene.write_bytes(b"mock scene only")
        self.out = self.base / "out"
        self.raw = dict(scene=str(self.scene), output=str(self.out),
                        frames=[dict(id=13, frame=-1.25)], width=8, height=6, samples=3)
        self.g0 = Obj(name="mock A", id="one", type="OPTIX", use=False)
        self.g1 = Obj(name="mock B", id="two", type="OPTIX", use=False)
        self.cpu = Obj(name="CPU", id="cpu", type="CPU", use=True)
        self.pref = Obj(devices=[self.cpu, self.g0, self.g1], refresh_devices=lambda: None)
        self.positions = []
        self.scene_obj = Obj(render=Obj(use_multiview=False, image_settings=Obj()),
                             cycles=Obj(), frame_set=lambda f, subframe: self.positions.append((f, subframe)))

        def render(write_still):
            self.assertTrue(write_still)
            s = self.scene_obj.render
            Path(s.filepath).write_bytes(png(s.resolution_x, s.resolution_y))
            return {"FINISHED"}

        self.bpy = Obj(data=Obj(filepath=str(self.scene)), app=Obj(version_string="test"),
                       context=Obj(scene=self.scene_obj, preferences=Obj(addons={"cycles": Obj(preferences=self.pref)})),
                       ops=Obj(render=Obj(render=render)))

    def test_blender_main_fractional_gpu_resume(self):
        self.raw["device"] = 1
        self.raw["noise_threshold"] = 0.05
        job = self.base / "job.json"
        job.write_text(json.dumps(self.raw), encoding="utf-8-sig")
        with patch.dict(sys.modules, {"bpy": self.bpy}), patch.object(sys, "argv", ["blender", "-b", "scene.blend", "-P", "worker.py", "--", "--job", str(job)]):
            worker.main()
            worker.main()
        self.assertEqual(self.positions, [(-2, 0.75)])
        self.assertEqual((self.cpu.use, self.g0.use, self.g1.use), (False, False, True))
        self.assertEqual(self.scene_obj.cycles.device, "GPU")
        meta = worker.record(self.out / "000013.json")
        self.assertEqual(meta["device"]["index"], 1)
        self.assertEqual(meta["device"]["name"], "mock B")
        self.assertEqual(meta["backend"], "OPTIX")
        self.assertEqual(meta["sha256"], hashlib.sha256((self.out/"000013.png").read_bytes()).hexdigest())
        self.assertEqual(meta["noise_threshold"], .05)
        self.assertGreaterEqual(meta["elapsed_seconds"], 0)

    def test_refuses_incompatible_backend_and_missing_device(self):
        for cfg in [dict(backend="AUTO"), dict(backend="OPTIX", device=7), dict(backend="CUDA")]:
            with self.subTest(cfg=cfg), self.assertRaises((ValueError, RuntimeError)):
                worker.run(dict(self.raw, **cfg), self.bpy)
            self.assertFalse(self.out.exists())

    def test_explicit_cpu_and_resume_after_corruption(self):
        raw = dict(self.raw, backend="CPU")
        worker.run(raw, self.bpy)
        self.assertEqual(self.scene_obj.cycles.device, "CPU")
        image = self.out / "000013.png"
        good = image.read_bytes()
        image.write_bytes(good[:-5])
        worker.run(raw, self.bpy)
        self.assertEqual(image.read_bytes(), good)
        self.assertEqual(len(self.positions), 2)

    def test_refuses_collision_even_if_old_png_missing(self):
        worker.run(self.raw, self.bpy)
        meta = (self.out / "000013.json").read_bytes()
        for adjust in [dict(samples=19), dict(frames=[dict(id=13, frame=5.5)])]:
            with self.subTest(adjust=adjust), self.assertRaisesRegex(RuntimeError, "different job"):
                worker.run(dict(self.raw, **adjust), self.bpy)
        (self.out / "000013.png").unlink()
        with self.assertRaisesRegex(RuntimeError, "different job"):
            worker.run(dict(self.raw, width=16), self.bpy)
        self.assertEqual((self.out / "000013.json").read_bytes(), meta)
        self.assertEqual(len(self.positions), 1)

    def test_recovers_commit_between_png_and_metadata(self):
        real_replace = os.replace

        def interrupt(src, dest):
            if Path(dest).suffix == ".json":
                raise OSError("simulated interrupt")
            real_replace(src, dest)

        with patch.object(os, "replace", side_effect=interrupt), self.assertRaises(OSError):
            worker.run(self.raw, self.bpy)
        self.assertTrue((self.out/"000013.png").exists())
        self.assertFalse((self.out/"000013.json").exists())
        worker.run(self.raw, self.bpy)
        self.assertTrue((self.out/"000013.json").exists())
        self.assertEqual(len(self.positions), 1)

    def test_rejects_wrong_claimed_digests_and_bad_jobs(self):
        for cfg in [dict(scene_sha256="wrong"), dict(config_sha256="wrong"),
                    dict(frames=[dict(id=1, frame=True)]),
                    dict(frames=[dict(id=0,frame=1),dict(id=0,frame=2)]),
                    dict(noise_threshold=float("nan")), dict(output="relative"),
                    dict(required_blender_version="different"), dict(device=True), dict(width=0)]:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                worker.run(dict(self.raw, **cfg), self.bpy)
        self.assertFalse(self.out.exists())

    def test_crc_invalid_nonreceipt_orphan_is_not_overwritten(self):
        self.out.mkdir()
        path = self.out / "000013.png"
        data = bytearray(png(8, 6))
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            worker.png_size(path)
        with self.assertRaisesRegex(RuntimeError, "Unowned"):
            worker.run(self.raw, self.bpy)
        self.assertEqual(data, path.read_bytes())

    def test_gpu_probe_reports_enumeration_not_render(self):
        with patch.object(shutil, "which", return_value=None):
            self.assertFalse(gpu.probe("absent")["available"])
        response = dict(blender_version="4.5.0", devices=[dict(name="mock", index=0, backend="OPTIX")])
        proc = Obj(returncode=0, stdout="notes\nRENDERGRID_DEVICES="+json.dumps(response)+"\n")
        with patch.object(shutil, "which", return_value="/mock/blender"), patch.object(subprocess, "run", return_value=proc):
            reply = gpu.probe("blender")
            self.assertTrue(reply["available"])
            self.assertFalse(reply["render_verified"])
            self.assertEqual(reply["devices"], response["devices"])


_BLENDER = shutil.which(os.environ.get("RENDERGRID_TEST_BLENDER", "blender"))


@unittest.skipUnless(_BLENDER, "set RENDERGRID_TEST_BLENDER to run real CPU smoke")
class RealBlenderSmoke(unittest.TestCase):
    def test_cli_cpu_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = root / "smoke.blend"
            script = Path(worker.__file__).resolve()
            make = f"import bpy; bpy.context.scene.cycles.use_denoising = False; bpy.ops.wm.save_as_mainfile(filepath={str(scene)!r})"

            def launch(args):
                run = subprocess.run([_BLENDER, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors="replace", timeout=150)
                self.assertEqual(run.returncode, 0, run.stdout[-3000:])
                return run.stdout

            launch(["--background","--factory-startup","--disable-autoexec","--python-exit-code","1","--python-expr", make])
            out = root / "frames"
            spec = dict(scene=str(scene), output=str(out), frames=[dict(id=0, frame=1.5)],
                        width=32, height=24, samples=1, backend="CPU")
            job = root / "job.json"
            job.write_text(json.dumps(spec), encoding="utf-8")
            args = ["--disable-autoexec","-b",str(scene),"--python-exit-code","1","-P",str(script),"--","--job",str(job)]
            self.assertIn("status=rendered", launch(args))
            self.assertEqual(worker.png_size(out / "000000.png"), (32,24))
            self.assertEqual(worker.record(out/"000000.json")["backend"], "CPU")
            self.assertIn("status=skipped", launch(args))
