
import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"

FALLBACK_PINS: list[dict[str, Any]] = [
    {
        "id": 1001,
        "title": "Fallback Pin",
        "category": "interior",
        "tags": ["minimalism", "aesthetic", "neutral", "warm"],
        "palette": "warm_beige",
        "saves_count": 900,
    }
]

FALLBACK_USER_BOARDS: dict[str, list[dict[str, Any]]] = {
    "u_1": [{"board_id": "b_fallback", "name": "Fallback Board", "pin_ids": [1001]}]
}


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return default


PINS: list[dict[str, Any]] = _load_json(DATA_DIR / "pins_sample.json", FALLBACK_PINS)
USER_BOARDS: dict[str, list[dict[str, Any]]] = _load_json(
    DATA_DIR / "boards_sample.json", FALLBACK_USER_BOARDS
)