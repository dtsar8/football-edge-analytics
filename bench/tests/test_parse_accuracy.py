"""Tests für parse.py (Log-Parsen) und die reinen Helfer in accuracy.py.

Für die Tests wird KEIN ultralytics/paho benötigt: accuracy.py importiert
ultralytics erst lazy in evaluate(), parse.py ist reine Stdlib.
"""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parse_mod = load_module("parse")
accuracy = load_module("accuracy")

TRTEXC_LOG = """\
[trtexec] Throughput: 123.4 qps
Latency: min = 4.0 ms, mean = 5.5 ms, median = 5.2 ms, percentile(95%) = 7.1 ms, percentile(99%) = 8.0 ms, max = 9.0 ms
"""
VAL_LOG = "               all        500          0      0.650      0.498      0.545      0.388\n"
TEGRA_LOG = """\
RAM 1000/7620MB VDD_IN 5000mW/5100mW gpu@55.0C
RAM 1000/7620MB VDD_IN 7000mW/7100mW gpu@56.5C
"""


class TestParse(unittest.TestCase):
    def test_parse_trtexec(self):
        row = parse_mod.parse_trtexec(TRTEXC_LOG)
        self.assertEqual(row["fps"], "123.4")
        self.assertEqual(row["lat_mean_ms"], "5.5")
        self.assertEqual(row["lat_p50_ms"], "5.2")
        self.assertEqual(row["lat_p95_ms"], "7.1")

    def test_parse_val_and_tegra(self):
        self.assertEqual(parse_mod.parse_val(VAL_LOG), ("0.545", "0.388"))
        self.assertEqual(parse_mod.parse_tegra(TEGRA_LOG), ("6.00", "56.5"))

    def test_build_rows_and_main_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            (raw / "trtexec_m0_demo.log").write_text(TRTEXC_LOG)
            (raw / "val_m0_demo.log").write_text(VAL_LOG)
            (raw / "tegra_m0_demo.log").write_text(TEGRA_LOG)

            out = Path(tmp) / "results" / "summary.csv"
            self.assertEqual(parse_mod.main([str(raw), str(out)]), 0)

            with out.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["tag"], "m0_demo")
            self.assertEqual(rows[0]["fps"], "123.4")
            self.assertEqual(rows[0]["mAP50"], "0.545")
            self.assertEqual(rows[0]["watt_mean"], "6.00")


    def test_empty_raw_dir_writes_header_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            out = Path(tmp) / "summary.csv"
            self.assertEqual(parse_mod.main([str(raw), str(out)]), 0)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn("tag", lines[0])


class TestAccuracyHelpers(unittest.TestCase):
    def test_tag_and_imgsz(self):
        self.assertEqual(accuracy.tag_of("models/yolo11n.pt"), "pytorch")
        self.assertEqual(accuracy.tag_of("models/engines/yolo11n_fp16_640.engine"), "trt_fp16")
        self.assertEqual(accuracy.imgsz_of("models/engines/yolo11n_int8_960.engine", 640), 960)
        self.assertEqual(accuracy.imgsz_of("models/yolo11n.pt", 640), 640)

    def test_with_deltas(self):
        rows = [
            {"map50": 0.50, "map50_95": 0.40,
             "per_class_map50_95": {"person": 0.50}},
            {"map50": 0.48, "map50_95": 0.39,
             "per_class_map50_95": {"person": 0.47}},
        ]
        out = accuracy.with_deltas([dict(r) for r in rows])
        self.assertEqual(out[1]["d_map50_pp"], -2.0)
        self.assertEqual(out[1]["d_map50_95_pp"], -1.0)
        self.assertEqual(out[1]["d_per_class_pp"]["person"], -3.0)


class TestPublishedResults(unittest.TestCase):
    def test_coco_results_file_is_well_formed(self):
        data = json.loads((HERE / "results" / "accuracy_coco.json").read_text())
        self.assertEqual(data["data"], "datasets/coco_val.yaml")
        tags = [r["tag"] for r in data["rows"]]
        self.assertEqual(tags, ["pytorch", "trt_fp32", "trt_fp16", "trt_int8"])
        for row in data["rows"]:
            self.assertTrue(0.0 <= row["map50"] <= 1.0)
            self.assertGreater(row["inference_ms"], 0)


    def test_football_results_well_formed_and_deltas_consistent(self):
        path = HERE / "results" / "accuracy_football.json"
        data = json.loads(path.read_text())
        self.assertEqual(data["data"], "datasets/football/data.yaml")
        rows = data["rows"]
        self.assertEqual([r["tag"] for r in rows],
                         ["pytorch", "trt_fp32", "trt_fp16", "trt_int8"])
        ref = rows[0]
        for row in rows:
            self.assertAlmostEqual(
                row["d_map50_95_pp"],
                round(100 * (row["map50_95"] - ref["map50_95"]), 2), places=2)
            self.assertGreater(row["inference_ms"], 0)
        # Ball ist die schwächste Klasse (dokumentierte Schwäche, kein Schönreden)
        self.assertLess(ref["per_class_map50_95"]["ball"], 0.2)

    def test_finetune_csv_last_epoch_and_e2e_files(self):
        csv_path = HERE / "results" / "finetune_yolo11n_results.csv"
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 60)
        last = rows[-1]
        self.assertEqual(last["epoch"], "60")
        self.assertAlmostEqual(float(last["metrics/mAP50(B)"]), 0.77471, places=5)

        for name, fps in (("e2e_football_pytorch.json", 20.24),
                          ("e2e_football_fp16.json", 26.6)):
            e2e = json.loads((HERE / "results" / name).read_text())
            self.assertEqual(e2e["frames"], 1150)
            self.assertAlmostEqual(e2e["fps_e2e"], fps, places=2)
            self.assertLessEqual(e2e["ball_frame_ratio"], 0.01)


if __name__ == "__main__":
    unittest.main()
