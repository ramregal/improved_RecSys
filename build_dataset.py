from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

RAW_CSV = Path(__file__).resolve().parent / "raw_data" / "pinterest.csv"
OUT_DIR = Path(__file__).resolve().parent / "app" / "data"

CATEGORIES = ["interior", "food", "tattoos", "fashion", "photography"]
PALETTES = ["warm_beige", "cream_sand", "sage_green", "terracotta_red", "monochrome_ink", "espresso_brown"]
TAG_POOL = [
    "minimalism", "aesthetic", "analog", "neutral", "warm", "vintage",
    "editorial", "modern", "cozy", "studio", "texture", "inspiration",
    "detail", "mood", "style", "curated", "clean", "art",
]


def _digest_int(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def main(max_pins: int = 120, max_boards: int = 30) -> None:
    board_sequences: dict[str, list[str]] = defaultdict(list)
    image_counts: Counter[str] = Counter()

    with RAW_CSV.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            board_id = (row.get("board_id") or "").strip()
            image = (row.get("image") or "").strip()
            if not board_id or not image:
                continue
            image_counts[image] += 1
            if len(board_sequences) < max_boards or board_id in board_sequences:
                if len(board_sequences[board_id]) < 15:
                    board_sequences[board_id].append(image)


    ordered_images: list[str] = []
    seen_images: set[str] = set()
    for seq in board_sequences.values():
        for img in seq:
            if img not in seen_images:
                seen_images.add(img)
                ordered_images.append(img)
                if len(ordered_images) >= max_pins:
                    break
        if len(ordered_images) >= max_pins:
            break

    allowed_images = set(ordered_images)
    image_to_id: dict[str, int] = {
        img: 1000 + idx for idx, img in enumerate(ordered_images, start=1)
    }


    user_boards: dict[str, list[dict[str, Any]]] = defaultdict(list)
    board_counter = 0
    for board_id, seq in board_sequences.items():
        mapped_ids = [image_to_id[img] for img in seq if img in allowed_images]
        if len(mapped_ids) < 2:
            continue
        board_counter += 1
        user_key = f"u_{(board_counter - 1) // 2 + 1}"
        user_boards[user_key].append(
            {
                "board_id": f"b_{board_id}",
                "name": f"Board {board_id}",
                "pin_ids": mapped_ids,
            }
        )

    pins: list[dict[str, Any]] = []
    for img in ordered_images:
        pin_id = image_to_id[img]
        h = _digest_int(img)
        category = CATEGORIES[h % len(CATEGORIES)]
        palette = PALETTES[(h // 7) % len(PALETTES)]
        tags = [
            TAG_POOL[(h + i * 3) % len(TAG_POOL)]
            for i in range(4)
        ]
        saves_count = 300 + (h % 1800) + image_counts[img] * 50
        pins.append(
            {
                "id": pin_id,
                "title": f"Pin {img[:10]}",
                "category": category,
                "tags": tags,
                "palette": palette,
                "saves_count": saves_count,
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "pins_sample.json").open("w", encoding="utf-8") as f:
        json.dump(pins, f, ensure_ascii=False, indent=2)

    with (OUT_DIR / "boards_sample.json").open("w", encoding="utf-8") as f:
        json.dump(dict(user_boards), f, ensure_ascii=False, indent=2)

    print(f"Saved {len(pins)} pins and {sum(len(v) for v in user_boards.values())} boards across {len(user_boards)} users.")


if __name__ == "__main__":
    main()