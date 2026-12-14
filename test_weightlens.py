import json
import tempfile
import unittest
from pathlib import Path

from weightlens import audit, main, read_shapes


class Checks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "input.json"

    def test_scalar_and_empty(self):
        result = audit({"a": [], "b": [0]}, {"a": [], "b": [0]})
        self.assertEqual(result["matched_elements"], 1)

    def test_prefix_both_directions(self):
        plain = {"x": [2]}
        wrapped = {"module.x": [2]}
        for a, b, side in [(plain, wrapped, "checkpoint"), (wrapped, plain, "target")]:
            report = audit(a, b)
            self.assertEqual(report["matched_keys"], 0)
            self.assertEqual(report["prefix_preview"]["strip_from"], side)

    def test_mixed_prefix(self):
        report = audit({"x": [1]}, {"x": [1], "module.x": [1]})
        self.assertNotIn("prefix_preview", report)
        self.assertEqual(report["unexpected"], ["module.x"])

    def test_shape(self):
        report = audit({"head": [3]}, {"head": [5]})
        self.assertEqual(report["shape_mismatch"]["head"]["actual"], [5])

    def test_invalid(self):
        for raw in ('{"a":[],"a":[]}', '{"a":[true]}', '{"a":[-1]}', '{}'):
            self.path.write_text(raw)
            with self.assertRaises(ValueError):
                read_shapes(self.path)

    def test_header(self):
        path = self.path.with_suffix(".safetensors")
        header = json.dumps({"x": {"dtype": "F32", "shape": [1],
                                   "data_offsets": [0, 4]}, "__metadata__": {}}).encode()
        header += b" " * (-len(header) % 8)
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
        self.assertEqual(read_shapes(path), {"x": [1]})
        path.write_bytes((100).to_bytes(8, "little") + b"{}")
        with self.assertRaises(ValueError):
            read_shapes(path)

    def test_cli(self):
        target = "examples/target.json"
        self.assertEqual(main([target, target]), 0)
        self.assertEqual(main([target, "examples/checkpoint.json"]), 1)

    def test_rank(self):
        from weightrank import rank
        target = Path("examples/target.json")
        rows = rank(read_shapes(target), [Path("examples/checkpoint.json"), target])
        self.assertTrue(rows[0]["exact"])
        self.assertFalse(rows[1]["exact"])
