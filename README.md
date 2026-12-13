# football-edge-analytics

**Status: im Aufbau** — Code wird nach Bereinigung schrittweise veröffentlicht.

Spieler- und Ballerkennung in Fußballvideos direkt auf dem Edge-Gerät (NVIDIA Jetson Orin).

## Geplant
- Erkennung + Tracking: YOLO + ByteTrack
- Fine-Tuning eines eigenen Modells auf Fußballdaten
- Export nach TensorRT (FP16 / INT8) und Vergleich der Varianten
- `bench/`: reproduzierbare Benchmarks (FPS, Latenz, Speicher, Leistungsaufnahme)
- Betrieb: Docker, systemd, Monitoring

## Limitations
Noch kein Code veröffentlicht. Zahlen erscheinen erst, wenn sie reproduzierbar gemessen sind.

## Lizenz
AGPL-3.0 (wegen Ultralytics YOLO).

---
🇬🇧 *Football player/ball detection and tracking on Jetson Orin: YOLO + ByteTrack, fine-tuning, TensorRT FP16/INT8, reproducible benchmarks. Work in progress.*
