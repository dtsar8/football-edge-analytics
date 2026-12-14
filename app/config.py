from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "jobs"
MODELS_DIR = ROOT / "models"
MAX_UPLOAD_BYTES = 400 * 1024 * 1024
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Lücken über dieser Dauer gehen nicht in die Distanz ein: Spieler verschwunden und an anderer Stelle wieder aufgetaucht.
DISTANCE_GAP_S = 0.75
POSSESSION_RESET_S = 1.5
POSSESSION_CONFIRM_FRAMES = 2
# Kontakt, wenn der Ball nicht weiter als dieser Anteil der Spieler-Höhe entfernt ist.
TOUCH_HEIGHT_FRACTION = 0.45
MIN_TOUCH_PX = 18.0
ACTIVITY_DISTANCE_WEIGHT = 0.7
ACTIVITY_POSSESSION_WEIGHT = 0.3

# Spieler-Speed messen wir in 1-s-Fenstern: Frame-zu-Frame-Speed rauscht durch Box-Jitter.
SPEED_WINDOW_S = 1.0
# Schuss: Ball löst sich vom Spieler und landet innerhalb SHOT_WINDOW_S in der Torzone, ohne angenommen zu werden.
# Torzonen – für eine feste Kamera aufs ganze Feld: Tor am linken/rechten Frame-Rand.
SHOT_WINDOW_S = 1.5
GOAL_ZONE_X = 0.07          # Anteil der Frame-Breite vom Rand
GOAL_ZONE_Y = (0.30, 0.70)  # Anteil der Frame-Höhe
SHOT_MIN_SPEED_W = 0.25     # Mindest-Ballgeschwindigkeit, Frame-Breiten pro Sekunde
# Schneller läuft ein Mensch nicht (Rekorde ≈ 36–38 km/h). Schnellere Segmente sind Track-Sprünge
# oder Skalenfehler: gehen weder in Distanz noch Speed ein.
MAX_PLAUSIBLE_KMH = 40.0
