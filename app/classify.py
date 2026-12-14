"""Detektor-Klassennamen -> Buchungsrollen.

Torwart zählt als Spieler: Wegen der seltenen Klasse wurde seine Spur
ursprünglich zusammen mit den Feldspielern geführt.
"""

BALL_NAMES = {"sports ball", "ball", "football", "soccer ball"}
REF_NAMES = {"referee", "ref", "official"}
GK_NAMES = {"goalkeeper", "goal keeper", "goalie", "gk"}
PLAYER_NAMES = {"person", "player", "football player", "soccer player"}


def classify_name(raw_name: str) -> tuple[str, str] | None:
    name = raw_name.strip().lower().replace("_", " ")
    if name in BALL_NAMES:
        return "Ball", "Ball"
    if name in REF_NAMES:
        return "Schiedsrichter", "Schiedsrichter"
    if name in GK_NAMES:
        return "Spieler", "Torwart"
    if name in PLAYER_NAMES:
        return "Spieler", "Feldspieler"
    return None
