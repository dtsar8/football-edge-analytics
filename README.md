# football-edge-analytics

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

**Status: im Aufbau** — Code wird nach Bereinigung schrittweise veröffentlicht.

Spieler- und Ballerkennung in Fußballvideos direkt auf dem Edge-Gerät (NVIDIA Jetson Orin).

## Roadmap

| # | Schritt | Nachweis | Status |
|---|---|---|---|
| 01 | Erkennung + Tracking: YOLO + ByteTrack (Dummy-/Beispieldaten) | Video-Demo läuft durch | offen |
| 02 | Fine-Tuning eines eigenen Modells auf Fußballdaten | Trainings-Log + Metriken | offen |
| 03 | Export nach TensorRT (FP16 / INT8), Variantenvergleich | Benchmark-Tabelle | offen |
| 04 | `bench/`: reproduzierbare Benchmarks (FPS, Latenz, Speicher, Leistungsaufnahme) | Ergebnisse in `bench/results/` | offen |
| 05 | Betrieb: Docker, systemd, Monitoring | Container + Service laufen auf Orin | offen |

Jeder Schritt als Issue → Branch → PR → Review → Merge → Tag. Keine Modellgewichte, keine echten Daten, IPs oder Zugangsdaten im Repo (siehe `.gitignore`).

## Limitations
Noch kein Code veröffentlicht. Zahlen erscheinen erst, wenn sie reproduzierbar gemessen sind.

## Lizenz
AGPL-3.0 (wegen Ultralytics YOLO).

---
🇬🇧 *Football player/ball detection and tracking on Jetson Orin: YOLO + ByteTrack, fine-tuning, TensorRT FP16/INT8, reproducible benchmarks. Work in progress.*
