import subprocess
import sys
from collections import deque
from pathlib import Path

import time

import cv2
import numpy as np

from app.camera import CameraMotion
from app.config import DISTANCE_GAP_S, MAX_PLAUSIBLE_KMH
from app.detect import crop_stands
from app.metrics import Det, MatchAccumulator, build_report

LIM_SPEED = ("Geschwindigkeit wird über 1-s-Segmente berechnet, Kamerabewegung wird herausgerechnet. Segmente über 40 km/h "
             "gelten als Track-Sprung und gehen weder in Distanz noch Geschwindigkeit ein.")
LIM_SCALE = ("Mehr als 20 % der Segmente über 40 km/h: Die Frame-Breite in Metern passt zu diesem Video nicht "
             "(Nahaufnahme, Zoom oder Perspektivwechsel). Kilometer und Geschwindigkeiten sind hier unzuverlässig.")

TRAIL = 24


def jersey_bgr(frame, xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    box_h = y2 - y1
    box_w = x2 - x1
    if box_h < 24 or box_w < 10:
        return None
    tx1 = x1 + int(box_w * 0.25)
    tx2 = x1 + int(box_w * 0.75)
    ty1 = y1 + int(box_h * 0.15)
    ty2 = y1 + int(box_h * 0.45)
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    med = np.median(crop.reshape(-1, 3), axis=0)
    return float(med[0]), float(med[1]), float(med[2])


# Markerfarben wie in der Clip-Beschriftung: Teams, Torwart, Schiedsrichter, Ball.
# BGR. Ellipse an den Füßen und Ball-Dreieck übernehmen nicht die Trikotfarbe.
_MARK_TEAM_A = (0, 140, 255)
_MARK_TEAM_B = (255, 191, 0)
_MARK_GK = (0, 215, 255)
_MARK_REF = (147, 20, 255)
_MARK_BALL = (255, 255, 255)


def _color_bgr(state) -> tuple[int, int, int]:
    if state.label == "Ball" or state.role == "Ball":
        return _MARK_BALL
    if state.label == "Schiedsrichter" or state.role == "Schiedsrichter":
        return _MARK_REF
    if state.role == "Torwart":
        return _MARK_GK
    if state.team == "Team A":
        return _MARK_TEAM_A
    if state.team == "Team B":
        return _MARK_TEAM_B
    return (80, 220, 180)


def _tag(state) -> str:
    if state.role == "Torwart":
        return "GK"
    if state.label == "Schiedsrichter" or state.role == "Schiedsrichter":
        return "REF"
    return ""


def _put_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    y = max(th + 6, y)
    x = max(0, x)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 8, y + base), color, -1)
    cv2.putText(frame, text, (x + 4, y - 2), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_ellipse(frame, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
    width = max(12, x2 - x1)
    center = ((x1 + x2) // 2, y2)
    axes = (width, max(4, int(0.35 * width)))
    cv2.ellipse(frame, center, axes, 0, -45, 235, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.ellipse(frame, center, axes, 0, -45, 235, color, 3, cv2.LINE_AA)


def _draw_ball(frame, x1: int, y1: int, x2: int, y2: int) -> None:
    tip_x = (x1 + x2) // 2
    tip_y = y1
    base, height = 18, 16
    vertices = np.array(
        [
            [tip_x - base // 2, tip_y - height],
            [tip_x + base // 2, tip_y - height],
            [tip_x, tip_y],
        ],
        np.int32,
    )
    cv2.fillPoly(frame, [vertices], _MARK_BALL)
    cv2.polylines(frame, [vertices], True, (0, 0, 0), 2, cv2.LINE_AA)


def _draw(frame, items: list[Det], states: dict, trails: dict):
    for det in items:
        state = states.get(det.track_id)
        if state is None:
            continue
        color = _color_bgr(state)
        x1, y1, x2, y2 = (int(round(float(v))) for v in det.xyxy)
        if state.label == "Ball":
            _draw_ball(frame, x1, y1, x2, y2)
            continue
        trail = trails.get(det.track_id)
        if trail and len(trail) > 1:
            pts = np.asarray(trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
        _draw_ellipse(frame, x1, y1, x2, y2, color)
        tag = _tag(state)
        _put_label(frame, f"#{det.track_id}" + (f" {tag}" if tag else ""), x1, y1 - 4, color)


def _open_writer(path: Path, fps: float, size: tuple[int, int]):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Ergebnis-Aufzeichnung konnte nicht geöffnet werden")
    return writer


class PipeWriter:
    """Ein Durchgang: Rohframes per stdin an ffmpeg/libx264 (läuft parallel zur Schleife).
    Orin Nano hat keinen NVENC – daher CPU-x264, aber ohne MJPG-Zwischenschritt und ohne zweites Transcoding."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], preset: str = "veryfast") -> None:
        w, h = size
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
            "-c:v", "libx264", "-preset", preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ]
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "ffmpeg nicht gefunden — bitte als Systempaket installieren") from exc

    def write(self, frame) -> None:
        try:
            self.proc.stdin.write(frame.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("ffmpeg-Pipe vorzeitig abgebrochen") from exc

    def release(self) -> None:
        # communicate() schliesst stdin und liest stderr (statt nur wait()):
        # Fehlertext von ffmpeg landet in der Exception, nicht im Nirgendwo.
        _out, err = self.proc.communicate()
        if self.proc.returncode != 0:
            detail = err.decode(errors="replace").strip()[-500:]
            raise RuntimeError(f"ffmpeg-Pipe fehlgeschlagen: {detail}")


def transcode(src: Path, dst: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def process_video(
    input_path: Path,
    work_dir: Path,
    detector,
    *,
    stride: int,
    crop_top: float,
    meters_per_pixel: float | None,
    frame_width_m: float | None = None,
    progress=None,
    timings: dict | None = None,
    encoder: str = "mjpg",
) -> dict:
    """timings: optionaler dict, wird mit Sekunden je Stufe gefüllt (Benchmark T1b)."""
    tm = timings if timings is not None else {}
    for k in ("decode", "detect", "track", "draw", "encode"):
        tm.setdefault(k, 0.0)
    clock = time.perf_counter
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Video lässt sich nicht öffnen")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if fps < 1 or fps > 240:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width_m and frame_width_m > 0 and width > 0:
        meters_per_pixel = frame_width_m / width
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(stride))
    out_fps = max(1.0, fps / stride)
    if encoder == "pipe":
        raw_path = work_dir / "annotated.mp4"
        writer = PipeWriter(raw_path, out_fps, (width, height))
    else:
        raw_path = work_dir / "annotated.avi"
        writer = _open_writer(raw_path, out_fps, (width, height))

    from trackers import ByteTrackTracker

    tracker = ByteTrackTracker(
        frame_rate=float(out_fps),
        lost_track_buffer=30,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        high_conf_det_threshold=0.25,
    )
    max_step = MAX_PLAUSIBLE_KMH / 3.6 / meters_per_pixel if meters_per_pixel else None
    acc = MatchAccumulator(max_step_px_s=max_step)
    camera = CameraMotion()
    trails: dict[int, deque] = {}
    frame_idx = 0
    processed = 0
    try:
        while True:
            c0 = clock()
            ok, frame = cap.read()
            tm["decode"] += clock() - c0
            if not ok:
                break
            if frame_idx % stride == 0:
                c0 = clock()
                detections = detector.detect(frame, frame_idx)
                detections = crop_stands(detections, height, crop_top)
                c1 = clock()
                tm["detect"] += c1 - c0
                tracked = tracker.update(detections)
                items = _items_from_tracked(tracked, frame)
                t = frame_idx / fps
                cam = camera.update(frame, [d.xyxy for d in items])
                acc.update(items, t, width, height, cam_offset=cam)
                for det in items:
                    fx = int(round((float(det.xyxy[0]) + float(det.xyxy[2])) / 2))
                    fy = int(round(float(det.xyxy[3])))
                    trails.setdefault(det.track_id, deque(maxlen=TRAIL)).append((fx, fy))
                c2 = clock()
                tm["track"] += c2 - c1
                _draw(frame, items, acc.states, trails)
                c3 = clock()
                tm["draw"] += c3 - c2
                writer.write(frame)
                tm["encode"] += clock() - c3
                processed += 1
            frame_idx += 1
            if progress and (frame_idx % 10 == 0 or frame_idx == total):
                progress(frame_idx, total)
    finally:
        cap.release()
        c0 = clock()
        writer.release()
        tm["encode"] += clock() - c0

    if processed == 0:
        raise RuntimeError("Keine Frames im Video")

    mp4_path = work_dir / "annotated.mp4"
    limitations = [
        "Ein Kontakt zählt einmal, wenn der Ball zwei Frames in Folge beim Spieler ist. Solange er ihn führt und nicht verliert, bleibt es derselbe Kontakt.",
        "Kilometer = Weg des Fußpunktes in der Bildebene. Die Frame-Breite in Metern wird manuell vorgegeben — kein GPS und keine Feldmarkierung.",
        "Zonen sind linkes, mittleres und rechtes Drittel des Frames — keine Angriffs-/Verteidigungszonen. Die Kamera unterscheidet sie nicht.",
        "Pass: Der Ball ist stabil zu einem anderen Spieler übergegangen. Kurze Detektor-Aussetzer werden über zwei Frames herausgefiltert.",
        "Aktivität ist ein Anteil innerhalb dieses Clips: 70 % Distanz, 30 % Ballbesitzzeit. Kein Match-Rating.",
        f"Track-Lücken über {DISTANCE_GAP_S:.2f} s gehen nicht in die Distanz ein.",
    ]
    if frame_width_m:
        limitations.insert(2, f"Für diesen Lauf wurde die Frame-Breite mit {frame_width_m:g} m angenommen.")
    else:
        limitations.insert(2, "Frame-Breite in Metern nicht angegeben — Kilometer nicht berechnet.")
    if "COCO" in getattr(detector, "name", ""):
        limitations.insert(
            0,
            "Aktuell COCO-Detektor. Er verwechselt Zuschauer mit Spielern und sieht den Ball kaum. Eigenes Modell: Datei models/football.pt.",
        )
    limitations.append(LIM_SPEED)
    steps = acc.accepted_steps + acc.rejected_steps
    if meters_per_pixel and steps and acc.rejected_steps / steps > 0.2:
        limitations.insert(0, LIM_SCALE)
    try:
        if encoder != "pipe":
            transcode(raw_path, mp4_path)
            raw_path.unlink(missing_ok=True)
    except Exception as exc:
        # Sichtbar machen statt nur zu schlucken (Degradation bleibt: Rohdatei behalten)
        print(f"Transkodierung fehlgeschlagen: {exc}", file=sys.stderr)
        limitations.append("H.264-Transkodierung fehlgeschlagen — Rohdatei behalten.")
        mp4_path = raw_path

    frame_dt = stride / fps
    video = {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "frames_read": frame_idx,
        "frames_processed": processed,
        "stride": stride,
        "duration_s": round(frame_idx / fps, 2),
    }
    return build_report(
        acc,
        video=video,
        frame_dt=frame_dt,
        meters_per_pixel=meters_per_pixel,
        detector_name=getattr(detector, "name", "Detektor"),
        limitations=limitations,
        frame_width_m=frame_width_m,
    )


_CLASS_FALLBACK = {
    0: ("Spieler", "Feldspieler"),
    1: ("Ball", "Ball"),
    2: ("Schiedsrichter", "Schiedsrichter"),
    3: ("Spieler", "Torwart"),
}


def _items_from_tracked(tracked, frame) -> list[Det]:
    if tracked is None or len(tracked) == 0 or tracked.tracker_id is None:
        return []
    labels = tracked.data.get("label") if tracked.data else None
    roles = tracked.data.get("role") if tracked.data else None
    items: list[Det] = []
    for i, track_id in enumerate(tracked.tracker_id):
        if track_id is None or int(track_id) < 0:
            continue
        class_id = int(tracked.class_id[i]) if tracked.class_id is not None else 0
        fallback = _CLASS_FALLBACK.get(class_id, ("Spieler", "Feldspieler"))
        label = str(labels[i]) if labels is not None else fallback[0]
        role = str(roles[i]) if roles is not None else fallback[1]
        xyxy = tuple(float(v) for v in tracked.xyxy[i])
        jersey = jersey_bgr(frame, xyxy) if label == "Spieler" else None
        items.append(
            Det(
                track_id=int(track_id),
                xyxy=xyxy,
                label=label,
                role=role,
                jersey_bgr=jersey,
            )
        )
    return items
