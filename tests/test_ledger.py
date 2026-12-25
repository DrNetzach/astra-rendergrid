"""Fault injection for recovery and cross-node merging. No external GPU or Python modules."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from rendergrid.ledger import merge, verify
from rendergrid.scheduler import make_plan


def emit(plan, entry, directory, color=37, size=None):
    """Small real RGB PNG; no fixtures or commercial scene assets."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    width, height = size or (plan["width"], plan["height"])
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanlines = (b"\x00" + bytes([color, 2, 3]) * width) * height
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scanlines))
            + chunk(b"IEND", b""))
    keys = ("width", "height", "backend", "config_sha256", "scene_sha256")
    record = dict({k: plan[k] for k in keys}, **entry, blender_version="4.5.0", sha256=hashlib.sha256(data).hexdigest())
    base = out / f"{entry['id']:06}"
    image, receipt = base.with_suffix(".png"), base.with_suffix(".json")
    image.write_bytes(data)
    receipt.write_text(json.dumps(record), encoding="utf-8")
    return image, receipt


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.scene = self.base / "demo.blend"
        self.scene.write_bytes(b"sample scene identity only")
        self.out = self.base / "render"
        self.plan = make_plan(self.scene, self.out, 1, 3, width=16, height=16)
        self.frame = self.plan["frames"][0]

    def test_empty_and_incomplete_pair(self):
        self.assertEqual(verify(self.plan)["missing"], [0, 1, 2])
        _, r = emit(self.plan, self.frame, self.out)
        r.unlink()
        report = verify(self.plan)
        self.assertFalse(report["ok"])
        self.assertIn("0", report["invalid"])
        self.assertEqual(report["missing"], [1, 2])

    def test_corrupt_pixels_rejected_even_with_updated_hash(self):
        p, r = emit(self.plan, self.frame, self.out)
        data = bytearray(p.read_bytes())
        data[-5] ^= 1
        p.write_bytes(data)
        receipt = json.loads(r.read_text())
        receipt["sha256"] = hashlib.sha256(data).hexdigest()
        r.write_text(json.dumps(receipt))
        self.assertIn("CRC", verify(self.plan)["invalid"]["0"])

    def test_sidecar_fingerprint_frame_hash_and_actual_dimensions(self):
        for delta in ({"frame": 0.5}, {"id": False}, {"width": 8}, {"backend": "CPU"},
                      {"config_sha256": "0" * 64}, {"scene_sha256": "0" * 64}, {"sha256": "0" * 64}):
            with self.subTest(delta=delta):
                _, r = emit(self.plan, self.frame, self.out)
                r.write_text(json.dumps(dict(json.loads(r.read_text()), **delta)))
                self.assertIn("0", verify(self.plan)["invalid"])
        emit(self.plan, self.frame, self.out, size=(8, 8))
        self.assertIn("0", verify(self.plan)["invalid"])

    def test_unexpected_noncanonical_filename_rejected(self):
        img, _ = emit(self.plan, self.frame, self.out)
        (self.out / "0.png").write_bytes(img.read_bytes())
        (self.out / "123456.png").write_bytes(img.read_bytes())
        self.assertEqual(verify(self.plan)["unexpected"], ["0.png", "123456.png"])

    def test_merge_identical_and_conflicting_sources(self):
        src, copy, bad = (self.base / n for n in ("node-1", "node-2", "node-3"))
        emit(self.plan, self.frame, src)
        emit(self.plan, self.frame, copy)
        emit(self.plan, self.frame, bad, color=18)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            merge(self.plan, [src, bad])
        self.assertEqual(verify(self.plan)["valid"], [])
        self.assertEqual(merge(self.plan, [src, copy])["imported"], 1)
        self.assertEqual(merge(self.plan, [copy])["imported"], 0)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            merge(self.plan, [bad])
        self.assertEqual((src / "000000.png").read_bytes(), (self.out / "000000.png").read_bytes())

    def test_cross_node_paths_and_incompatible_settings(self):
        src = self.base / "node-1" / "output"
        relocated = self.base / "copy.blend"
        relocated.write_bytes(self.scene.read_bytes())
        other = make_plan(relocated, src, 1, 3, width=16, height=16)
        for e in other["frames"]:
            emit(other, e, src)
        self.assertTrue(merge(self.plan, [src])["ok"])
        changed = make_plan(relocated, src, 1, 3, width=16, height=16, samples=7)
        emit(changed, self.frame, src)
        with self.assertRaisesRegex(ValueError, "invalid source"):
            merge(self.plan, [src])

    def test_mixed_blender_versions_are_not_merged(self):
        src1, src2 = self.base / "v1", self.base / "v2"
        emit(self.plan, self.plan["frames"][0], src1)
        _, receipt = emit(self.plan, self.plan["frames"][1], src2)
        receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), blender_version="4.4.0")))
        with self.assertRaisesRegex(ValueError, "versions"):
            merge(self.plan, [src1, src2])
        self.assertEqual(verify(self.plan)["valid"], [])

    def test_output_lock_is_exclusive_and_reusable(self):
        from rendergrid.ledger import output_lock
        with output_lock(self.out):
            with self.assertRaisesRegex(RuntimeError, "in use"):
                with output_lock(self.out):
                    self.fail("acquired twice")
        with output_lock(self.out):
            self.assertTrue(self.out.is_dir())

