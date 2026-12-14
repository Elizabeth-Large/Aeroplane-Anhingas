import csv
import os
from collections import Counter

CSV_IN = "BEST_COMBINED_dots.csv"
OUT_DIR = "runs"
PAUSE_CHANGE = 15
MARGIN_BEFORE = 1
MARGIN_AFTER = 0


def main():
    with open(CSV_IN) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    counts = Counter(int(r[0]) for r in rows)
    first, last = min(counts), max(counts)

    spans, start = [], None
    for n in range(first + 1, last + 2):
        big = n <= last and abs(counts[n] - counts[n - 1]) >= PAUSE_CHANGE
        if big and start is None:
            start = n
        elif not big and start is not None:
            spans.append((start - MARGIN_BEFORE, n - 1 + MARGIN_AFTER))
            start = None

    los = [first] + [b + 1 for _, b in spans]
    his = [a - 1 for a, _ in spans] + [last]

    os.makedirs(OUT_DIR, exist_ok=True)
    n = 0
    for lo, hi in zip(los, his):
        part = [r for r in rows if lo <= int(r[0]) <= hi]
        if not part:
            continue
        n += 1
        path = os.path.join(OUT_DIR, f"run{n}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(part)
        print(f"{path}: frames {lo}-{hi}, {len(part)} dots")
    for a, b in spans:
        print(f"excluded frames {a}-{b}")


if __name__ == "__main__":
    main()