"""Scheduler unit/integration tests; FFmpeg integration runs when binaries are available."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from rendergrid import scheduler as s
try:
    from .test_ledger import emit
except ImportError:
    from test_ledger import emit


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = self.root / "scene with spaces.blend"
        self.scene.write_bytes(b"sample scene identity only")
        self.out = self.root / "output"
        self.plan = s.make_plan(self.scene, self.out, 0, 2, 30, 60, width=16, height=16)

    def test_interval_is_duration_and_fractional_rate(self):
        p = s.make_plan(self.scene, self.out, 0, 29, 30, 60)
        self.assertEqual(len(p["frames"]), 60)
        self.assertEqual(p["frames"][-1], {"id": 59, "frame": 29.5})
        p = s.make_plan(self.scene, self.out, 1, 24, "24000/1001", "30000/1001")
        self.assertEqual(len(p["frames"]), 30)
        self.assertEqual(p["frames"][-1]["frame"], float(1 + 29 * Fraction(4, 5)))

    def test_invalid_frame_setting_and_configuration(self):
        with self.assertRaises(ValueError):
            s.make_plan(self.scene, self.out, 0, 2, source_fps=0)
        with self.assertRaises(ValueError):
            s.split_plan(dict(self.plan, samples=10), 2)
        with self.assertRaises(ValueError):
            s.split_plan(dict(self.plan, frames=self.plan["frames"] * 2), 2)
        with self.assertRaises(ValueError):
            s.make_plan(self.scene, self.out, 10, 2)

    def test_partition_and_offline_manifests(self):
        jobs = s.write_jobs(self.plan, self.root / "shards", 4)
        self.assertEqual(len(jobs), 4)
        groups = [json.loads(p.read_text(encoding="utf-8"))["frames"] for p in jobs]
        ids = [f["id"] for g in groups for f in g]
        self.assertCountEqual(ids, range(6))
        self.assertTrue(all(g for g in groups))
        self.assertEqual(len(s.split_plan(self.plan, 10)), 6)
        with self.assertRaises(FileExistsError):
            s.write_jobs(self.plan, self.root / "shards", 4)

    def fake_blender(self, binary, manifest, job):
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8")), job)
        for e in job["frames"]:
            emit(job, e, job["output"], color=e["id"])
        return {"device": job.get("device"), "frames": len(job["frames"]), "elapsed_seconds": .1}

    def test_parallel_resume_and_gpu_allocation(self):
        with patch.object(s, "_execute", side_effect=self.fake_blender):
            report = s.run_plan(self.plan, devices=[2, 5], workers_per_device=2)
            self.assertTrue(report["ok"])
            self.assertCountEqual([v["device"] for v in report["workers"]], [2, 2, 5, 5])
            self.assertEqual(sum(v["frames"] for v in report["workers"]), 6)
            self.assertEqual(s.run_plan(self.plan)["skipped"], 6)
            p = self.out / "000004.png"
            p.write_bytes(b"bad")
            s0 = (self.out / "000000.png").stat().st_mtime_ns
            again = s.run_plan(self.plan)
            self.assertEqual((again["skipped"], again["rendered"]), (5, 1))
            self.assertEqual((self.out / "000000.png").stat().st_mtime_ns, s0)
            self.assertTrue(s.verify(self.plan)["ok"])
        with self.assertRaises(ValueError):
            s.run_plan(self.plan, devices=[1, 1])

    def test_worker_error_and_changed_scene(self):
        with patch.object(s.subprocess, "run") as run:
            run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "exit 1"):
                s.run_plan(self.plan, blender="Blender CLI")
            args, kwargs = run.call_args
            self.assertEqual(args[0][0], "Blender CLI")
            self.assertLess(args[0].index("--python-exit-code"), args[0].index("-P"))
            self.assertFalse(kwargs.get("shell", False))
        with patch.object(s, "_execute", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "without valid output"):
                s.run_plan(self.plan)
        self.scene.write_bytes(b"changed scene")
        with self.assertRaisesRegex(ValueError, "scene bytes"):
            s.run_plan(self.plan)

    def test_benchmark_observes_real_jobs_and_does_not_touch_output(self):
        with patch.object(s, "_execute", side_effect=self.fake_blender):
            b = s.benchmark(self.plan, concurrencies=(1, 2), frame_count=3)
        self.assertTrue(b["ok"])
        self.assertFalse(self.out.exists())
        self.assertEqual(b["sample_ids"], [0, 2, 5])
        for trial in b["trials"]:
            self.assertGreater(trial["elapsed_seconds"], 0)
            self.assertAlmostEqual(trial["fps"], 3/trial["elapsed_seconds"])
        self.assertEqual(b["recommendation"], max(b["trials"], key=lambda t: t["fps"])["workers_per_device"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe unavailable")
    def test_real_h264_at_rational_fps_and_no_clobber(self):
        plan = s.make_plan(self.scene, self.out, 1, 2, "30000/1001", "60000/1001", width=16, height=16)
        video = self.root / "film.mp4"
        with self.assertRaisesRegex(ValueError, "validation"):
            s.encode(plan, video)
        for frame in plan["frames"]:
            emit(plan, frame, self.out, color=frame["id"] * 50)
        self.assertEqual(s.encode(plan, video), video.resolve())
        self.assertGreater(video.stat().st_size, 100)
        with self.assertRaises(FileExistsError):
            s.encode(plan, video)

    def test_weighted_quota_disjoint_deterministic_and_strongest_available(self):
        plan = s.make_plan(self.scene, self.out, 1, 70)
        jobs = s.split_plan(plan, 3, [1, 2, 4])
        self.assertEqual([len(j["frames"]) for j in jobs], [10, 20, 40])
        self.assertCountEqual([f["id"] for j in jobs for f in j["frames"]], range(70))
        self.assertEqual(jobs, s.split_plan(plan, 3, [1, 2, 4]))
        tiny = s.make_plan(self.scene, self.out, 1, 1)
        self.assertEqual(s.write_jobs(tiny, self.root/"tiny", 3, [1, 1, 2])[0].name, "node-003.json")
        for weights in ([1], [-1, 1, 2], [0, 1, 2], ["nan", 1, 2]):
            with self.assertRaises(ValueError):
                s.split_plan(plan, 3, weights)

    def test_missing_only_dispatch_and_truncated_encode(self):
        for frame in self.plan["frames"][:-1]:
            emit(self.plan, frame, self.out)
        shards = s.write_jobs(self.plan, self.root/"pending", 2, [1, 2], only_pending=True)
        job = json.loads(shards[0].read_bytes())
        self.assertEqual([f["id"] for f in job["frames"]], [5])
        self.assertEqual(job["required_blender_version"], "4.5.0")
        with self.assertRaisesRegex(ValueError, "partial"):
            s.encode(dict(self.plan, frames=self.plan["frames"][:-1]), self.root/"partial.mp4")
        emit(self.plan, self.plan["frames"][-1], self.out)
        self.assertEqual(s.write_jobs(self.plan, self.root/"clean", 2, only_pending=True), [])

