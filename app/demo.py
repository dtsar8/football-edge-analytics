"""Kurzer Clip, in dem die Spielerpositionen vorher bekannt sind.

Damit lassen sich Tracking und Tabelle ohne heruntergeladene Gewichte prüfen.
"""

import cv2
import numpy as np

DEMO_W = 960
DEMO_H = 540
DEMO_FPS = 30
DEMO_FRAMES = 90


def scene(frame_idx: int) -> list[dict]:
    t = frame_idx / DEMO_FPS
    duration = (DEMO_FRAMES - 1) / DEMO_FPS
    progress = min(t, duration) / duration
    ax = 80 + (620 * progress)
    bx = 860 - (620 * progress)
    # Spieler laufen auf versetzten „Bahnen“, damit sich die Boxen an der Begegnung nicht überlappen.
    # Bis zur Mitte hat Blau den Ball, danach Rot.
    if frame_idx < DEMO_FRAMES // 2:
        ball = (ax + 30, 312, ax + 46, 328)
    else:
        ball = (bx + 8, 500, bx + 24, 516)
    return [
        {
            "xyxy": (ax, 220, ax + 46, 340),
            "name": "player",
            "color": (210, 70, 40),
        },
        {
            "xyxy": (bx, 400, bx + 46, 530),
            "name": "player",
            "color": (40, 40, 210),
        },
        {
            "xyxy": (24, 170, 70, 300),
            "name": "goalkeeper",
            "color": (40, 180, 30),
        },
        {
            "xyxy": (890, 170, 936, 300),
            "name": "goalkeeper",
            "color": (30, 170, 40),
        },
        {
            "xyxy": (450, 40, 490, 140),
            "name": "referee",
            "color": (20, 20, 20),
        },
        {
            "xyxy": ball,
            "name": "ball",
            "color": (240, 240, 240),
        },
    ]


def write_demo_video(path) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        DEMO_FPS,
        (DEMO_W, DEMO_H),
    )
    if not writer.isOpened():
        raise RuntimeError("Demo-Video konnte nicht erstellt werden")
    for i in range(DEMO_FRAMES):
        frame = np.zeros((DEMO_H, DEMO_W, 3), dtype=np.uint8)
        frame[:] = (40, 110, 45)
        cv2.rectangle(frame, (0, 0), (DEMO_W - 1, DEMO_H - 1), (230, 240, 230), 4)
        cv2.line(frame, (DEMO_W // 2, 0), (DEMO_W // 2, DEMO_H), (230, 240, 230), 2)
        for obj in scene(i):
            x1, y1, x2, y2 = (int(v) for v in obj["xyxy"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), obj["color"], -1)
        writer.write(frame)
    writer.release()


class ScriptDetector:
    """Detektor mit festem Szenario. Klasse und Box decken sich mit dem Clip."""

    name = "Skript-Detektor (Demo, ohne Modell)"

    def detect(self, frame, frame_idx: int):
        objects = scene(frame_idx)
        xyxy = []
        conf = []
        class_id = []
        labels = []
        roles = []
        for obj in objects:
            xyxy.append(obj["xyxy"])
            conf.append(0.99)
            label_role = {
                "player": (0, "Spieler", "Feldspieler"),
                "goalkeeper": (3, "Spieler", "Torwart"),
                "referee": (2, "Schiedsrichter", "Schiedsrichter"),
                "ball": (1, "Ball", "Ball"),
            }[obj["name"]]
            class_id.append(label_role[0])
            labels.append(label_role[1])
            roles.append(label_role[2])
        import supervision as sv

        detections = sv.Detections(
            xyxy=np.asarray(xyxy, dtype=float),
            confidence=np.asarray(conf, dtype=float),
            class_id=np.asarray(class_id, dtype=int),
        )
        detections.data["label"] = np.asarray(labels, dtype=object)
        detections.data["role"] = np.asarray(roles, dtype=object)
        return detections
