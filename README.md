# football-edge-analytics

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/dtsar8/football-edge-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/dtsar8/football-edge-analytics/actions/workflows/ci.yml)

**Status: im Aufbau** — Code wird nach Bereinigung schrittweise veröffentlicht.

Spieler- und Ballerkennung in Fußballvideos direkt auf dem Edge-Gerät (NVIDIA Jetson Orin).

## Roadmap

| # | Schritt | Nachweis | Status |
|---|---|---|---|
| 01 | Erkennung + Tracking: YOLO + ByteTrack (Dummy-/Beispieldaten) | Video-Demo läuft durch | offen |
| 02 | Fine-Tuning eines eigenen Modells auf Fußballdaten | Trainings-Log + Metriken | offen |
| 03 | Export nach TensorRT (FP16 / INT8), Variantenvergleich | Benchmark-Tabelle | teilweise (Export-Skript + COCO-Vergleich in `bench/`) |
| 04 | `bench/`: reproduzierbare Benchmarks (FPS, Latenz, Speicher, Leistungsaufnahme) | Ergebnisse in `bench/results/` | umgesetzt (Harness + COCO-Ergebnisse; E2E offen) |
| 05 | Betrieb: Docker, systemd, Monitoring | Container + Service laufen auf Orin | offen |

Jeder Schritt als Issue → Branch → PR → Review → Merge → Tag. Keine Modellgewichte, keine echten Daten, IPs oder Zugangsdaten im Repo (siehe `.gitignore`).

## Limitations
Bench-Harness und COCO-Genauigkeitswerte sind veröffentlicht (`bench/`); App-Pipeline (E2E) und Fine-Tuning-Läufe folgen. Zahlen erscheinen nur mit reproduzierbaren Läufen — publizierte Werte stehen in `bench/results/`.

## Lizenz
AGPL-3.0 (wegen Ultralytics YOLO).

---
🇬🇧 *Football player/ball detection and tracking on Jetson Orin: YOLO + ByteTrack, fine-tuning, TensorRT FP16/INT8, reproducible benchmarks. Work in progress.*
