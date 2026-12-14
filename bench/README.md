# Benchmark-Harness (Jetson)

Reproduzierbare Benchmarks für YOLO-Modelle auf dem Jetson: TensorRT-Engines
bauen, Leistungsaufnahme/Latenz über eine Power-Mode-Matrix messen,
Genauigkeit (PyTorch vs. TensorRT) auf demselben Val-Split vergleichen
und alles in CSV/JSON zusammenfassen.

## Voraussetzungen

- Jetson Orin mit JetPack (TensorRT, `trtexec` unter `/usr/src/tensorrt/bin`,
  `nvpmodel`/`jetson_clocks`/`tegrastats` vorhanden) — die Skripte laufen
  im TensorRT-Container/auf dem Gerät, nicht auf dem PC.
- Python mit Ultralytics: `pip install -r bench/requirements.txt`
- Gewichte als Datei bereitgelegt, z. B. `models/yolo11n.pt`
  (Ultralytics-Download, nicht im Repo), plus ein `dataset.yaml` mit
  Val-Split (z. B. COCO, öffentlich).

Erwartete Ablage ab Repo-Root (Arbeitsverzeichnis):

```
models/                 Gewichte (.pt, gitignored)
models/engines/         gebaute TensorRT-Engines (gitignored, gerätespezifisch)
datasets/               dataset.yaml + Daten (gitignored)
raw/                    Logs der Läufe (gitignored)
bench/results/          publizierte, aggregierte Ergebnisse (JSON)
```

## Ablauf

```bash
# 1) Umgebung festhalten (L4T, Paketstände, Power-Mode)
bash bench/env_capture.sh

# 2) Engines bauen (FP32/FP16; INT8 nur mit echter Kalibrierdaten-dataset.yaml)
bash bench/build_engines.sh models/yolo11n.pt - 640
bash bench/build_engines.sh models/yolo11n.pt datasets/coco_val.yaml 640   # inkl. INT8

# 3) Matrix: Power-Mode × Engine (FPS/Latenz via trtexec, mAP via yolo val,
#    Watt/Temperatur via tegrastats). MODES anpassen, z. B. MODES="1 0"
DATA=datasets/coco_val.yaml bash bench/run_matrix.sh

# 4) Logs zu CSV verdichten
python3 bench/parse.py raw bench/results/summary.csv

# 5) Genauigkeit PyTorch vs. TensorRT auf demselben Split (Referenz zuerst)
python3 bench/accuracy.py --data datasets/coco_val.yaml \
  models/yolo11n.pt models/engines/yolo11n_fp32_640.engine \
  models/engines/yolo11n_fp16_640.engine models/engines/yolo11n_int8_640.engine \
  --out bench/results/accuracy_coco.json

# E2E-Demo der App-Pipeline ohne Gewichte (braucht ffmpeg + requirements.txt im Repo-Root)
python3 -m bench.e2e --demo --out /tmp/e2e.json

# Optional: Fine-Tuning (GPU-Maschine/Colab)
python3 bench/train.py --data datasets/mydata.yaml --model yolov8n.pt --epochs 50
```

## Publizierte Ergebnisse: COCO (yolo11n, 640px, Jetson Orin)

Aus `results/accuracy_coco.json` (öffentlicher COCO-Val-Split,
Referenz = PyTorch, Δ in Prozentpunkten):

| Modell | mAP50 | mAP50-95 | Δ mAP50-95 | Inferenz (ms) |
|---|---:|---:|---:|---:|
| pytorch | 0.5462 | 0.3888 | — | 28.57 |
| trt_fp32 | 0.5450 | 0.3878 | −0.09 pp | 19.87 |
| trt_fp16 | 0.5450 | 0.3880 | −0.08 pp | 11.00 |
| trt_int8 | 0.5338 | 0.3768 | −1.20 pp | 8.79 |

Lesart: FP16 kostet praktisch keine Genauigkeit und ist ~2,6× schneller
als PyTorch; INT8 ist am schnellsten, verliert aber ~1,2 pp mAP50-95.

Owner/On-Call: `@dtsar8` (siehe `.github/CODEOWNERS`).

## Test

```bash
python3 -m unittest discover -s bench/tests -v   # Parser + Accuracy-Helfer
shellcheck bench/*.sh
```

CI prüft Logik und Shell-Skripte — echte Benchmarks brauchen das Gerät
(s. Voraussetzungen) und laufen nicht in CI.

## Grenzen (Limitations)

- `e2e.py` (Decode+Detect+Track über die App-Pipeline) ist enthalten und
  läuft im Demo-Modus ohne Gewichte (`python3 -m bench.e2e --demo`);
  der Lauf mit echtem Modell braucht Ultralytics + Gewichte auf dem Gerät.
- Fine-Tuning-Ergebnisse auf dem privaten Fußball-Datensatz sind noch
  nicht publiziert (Datensatz und Gewichte bleiben aussen vor;
  aggregierte Metriken folgen mit der Beschreibung des Setups).
- Engines sind gerätespezifisch und werden nicht eingecheckt
  (`*.engine`, `*.pt` in `.gitignore`); Roh-Logs unter `raw/` ebenso.

---
🇬🇧 *Jetson benchmark harness: build TensorRT engines, run power-mode ×
engine matrix (trtexec, tegrastats, val), compare PyTorch vs TensorRT
accuracy. Published COCO numbers: FP16 keeps accuracy at ~2.6× speed;
INT8 is fastest with −1.2 pp mAP. App-pipeline E2E and football fine-tune
results follow.*
