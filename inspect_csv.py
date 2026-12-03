import csv
from pathlib import Path

csv_path = Path(__file__).resolve().parent / "raw_data" / "pinterest.csv"

with csv_path.open("r", encoding="utf-8", errors="replace") as f:
    reader = csv.reader(f)
    headers = next(reader)
    rows = [next(reader) for _ in range(3)]

print("COLUMNS:", headers)
for i, row in enumerate(rows, start=1):
    print(f"ROW {i}:", row)