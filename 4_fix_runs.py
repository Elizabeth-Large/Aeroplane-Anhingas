import bisect
import csv
import os
import shutil
from string import ascii_lowercase

SRC = "runs"
DST = "runs_fixed"
SPLITS = {
    "run2": [154],
    "run14": [953],
}


def main():
    os.makedirs(DST, exist_ok=True)
    for name in os.listdir(SRC):
        run = os.path.splitext(name)[0]
        if run not in SPLITS:
            shutil.copy(os.path.join(SRC, name), DST)
            continue

        with open(os.path.join(SRC, name)) as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        cuts = sorted(SPLITS[run])
        fi = header.index("frame")
        parts = [[] for _ in range(len(cuts) + 1)]
        for r in rows:
            parts[bisect.bisect_right(cuts, int(r[fi]))].append(r)

        for letter, part in zip(ascii_lowercase, parts):
            path = os.path.join(DST, f"{run}{letter}.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(part)
            print(f"{path}: {len(part)} dots")


if __name__ == "__main__":
    main()