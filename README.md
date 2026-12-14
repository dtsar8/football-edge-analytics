# football-edge-analytics

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/dtsar8/football-edge-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/dtsar8/football-edge-analytics/actions/workflows/ci.yml)

**Status: im Aufbau** — Code wird nach Bereinigung schrittweise veröffentlicht.

Spieler- und Ballerkennung in Fußballvideos direkt auf dem Edge-Gerät (NVIDIA Jetson Orin).

## App-Pipeline

`app/` enthält die Verarbeitungskette: Detektion (YOLO/TensorRT oder
Skript-Demo ohne Gewichte) → ByteTrack-Tracking → Kamera-Bewegungskorrektur
→ Metriken (Distanz, Speed-Fenster, Ballbesitz, Pässe, Schüsse, Zonen)
→ annotiertes Video + JSON-Report. Der Demo-Modus läuft komplett ohne
Modellgewichte und ist in CI als E2E-Test verdrahtet:

Voraussetzungen: Python 3.11+ (CI nutzt 3.12) und `ffmpeg` als
Systempaket (`apt-get install ffmpeg`), Python-Abhängigkeiten per
`requirements.txt`. Ultralytics/Gewichte werden für den Demo-Modus
nicht gebraucht.

```bash
pip install -r requirements.txt
python3 -m bench.e2e --demo --out /tmp/e2e.json
```

Die Web-Oberfläche (Server/Templates) folgt in einem späteren Schritt.

## Roadmap

| # | Schritt | Nachweis | Status |
|---|---|---|---|
| 01 | Erkennung + Tracking: YOLO + ByteTrack (Dummy-/Beispieldaten) | Video-Demo läuft durch | umgesetzt (Pipeline + E2E-Demo; Lauf mit echtem Modell offen) |
| 02 | Fine-Tuning eines eigenen Modells auf Fußballdaten | Trainings-Log + Metriken | umgesetzt (60 Epochen, Metriken publiziert; Datensatz/Gewichte privat) |
| 03 | Export nach TensorRT (FP16 / INT8), Variantenvergleich | Benchmark-Tabelle | umgesetzt (Genauigkeitsvergleich COCO + Fußball in `bench/results/`) |
| 04 | `bench/`: reproduzierbare Benchmarks (FPS, Latenz, Speicher, Leistungsaufnahme) | Ergebnisse in `bench/results/` | umgesetzt (Harness + COCO/Fußball-Ergebnisse + E2E-Messungen auf Gerät) |
| 05 | Betrieb: Docker, systemd, Monitoring | Container + Service laufen auf Orin | teilweise (Docker/systemd-Betrieb im Aufbau) |

Geplant: Smartphone-Version (Android) der Edge-AI-Fußballanalyse in einem separaten Repository (Projekt: football-edge-analytics).

Jeder Schritt als Issue → Branch → PR → Review → Merge → Tag. Keine Modellgewichte, keine echten Daten, IPs oder Zugangsdaten im Repo (siehe `.gitignore`).

## Limitations
Bench-Harness, COCO- und Fußball-Genauigkeitswerte (aggregiert) und die App-Pipeline (`app/`, Demo-Modus ohne Gewichte) sind veröffentlicht; Web-UI folgt. Fußball-Datensatz und -Gewichte bleiben privat — diese Zahlen sind daher nicht von Dritten reproduzierbar (die COCO-Zahlen schon). Publizierte Werte stehen in `bench/results/`.

## Lizenz
AGPL-3.0 (wegen Ultralytics YOLO).

---
🇬🇧 *Football player/ball detection and tracking on Jetson Orin: YOLO + ByteTrack, fine-tuning, TensorRT FP16/INT8, reproducible benchmarks. Work in progress.*
