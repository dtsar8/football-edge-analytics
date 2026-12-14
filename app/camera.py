"""Schätzung der Kamerabewegung zwischen Frames (Schwenk, Drohne).

Ohne sie würde Kamerabewegung in Distanz und Speed der Spieler eingehen.
Wir nehmen Hintergrundpunkte außerhalb der Boxen, verfolgen sie mit Optical Flow (Lucas–Kanade)
und bilden den Median-Shift. Der akkumulierte Shift wird von den Fußpositionen abgezogen,
so zählt der Weg in Feldkoordinaten statt Frame-Koordinaten. Zoom wird nicht berücksichtigt.
"""
import cv2
import numpy as np

WORK_W = 320          # Breite des verkleinerten Frames für den Fluss
MAX_POINTS = 150
MIN_POINTS = 12       # weniger Punkte – Shift wird nicht geschätzt (zählt als 0)


class CameraMotion:
    def __init__(self) -> None:
        self.prev_gray = None
        self.prev_pts = None
        self.scale = 1.0
        self.offset = (0.0, 0.0)   # akkumulierter Bild-Shift, px im Ausgangsframe
        self.last_shift = (0.0, 0.0)

    def _mask(self, shape, boxes) -> np.ndarray:
        mask = np.full(shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            pad = 4
            mask[max(0, int(y1 * self.scale) - pad): int(y2 * self.scale) + pad,
                 max(0, int(x1 * self.scale) - pad): int(x2 * self.scale) + pad] = 0
        return mask

    def update(self, frame, boxes) -> tuple[float, float]:
        """Gibt den akkumulierten Bild-Shift (dx, dy) nach diesem Frame zurück."""
        h, w = frame.shape[:2]
        self.scale = WORK_W / float(w)
        gray = cv2.cvtColor(cv2.resize(frame, (WORK_W, max(1, int(h * self.scale)))), cv2.COLOR_BGR2GRAY)
        shift = (0.0, 0.0)
        if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= MIN_POINTS:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None,
                                                      winSize=(21, 21), maxLevel=3)
            ok = status.reshape(-1) == 1
            if ok.sum() >= MIN_POINTS:
                d = (nxt[ok] - self.prev_pts[ok]).reshape(-1, 2)
                shift = (float(np.median(d[:, 0])) / self.scale, float(np.median(d[:, 1])) / self.scale)
        self.offset = (self.offset[0] + shift[0], self.offset[1] + shift[1])
        self.last_shift = shift
        self.prev_pts = cv2.goodFeaturesToTrack(gray, MAX_POINTS, 0.01, 8, mask=self._mask(gray.shape, boxes))
        self.prev_gray = gray
        return self.offset
