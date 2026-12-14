import csv
import glob
import json
import os
import re
from collections import defaultdict

SRC = "runs_fixed_filtered"
OUT = "final.json"
FPS = None


def run_key(path):
    name = os.path.splitext(os.path.basename(path))[0].removeprefix("run")
    num, suffix = re.match(r"(\d+)(.*)", name).groups()
    return int(num), suffix


def main():
    result = {}
    for path in sorted(glob.glob(os.path.join(SRC, "run*.csv")), key=run_key):
        frames = defaultdict(list)
        times = {}
        with open(path) as f:
            for r in csv.DictReader(f):
                n = int(r["frame"])
                frames[n].append((float(r["x"]), float(r["y"])))
                times[n] = n / FPS if FPS else float(r["time_s"])

        points = []
        for n in sorted(frames):
            xs, ys = zip(*frames[n])
            points.append([round(times[n], 4), round(sum(xs) / len(xs), 2), round(sum(ys) / len(ys), 2)])

        num, suffix = run_key(path)
        result[f"{num}{suffix}"] = points
        print(f"run{num}{suffix}: {len(points)} points")

    with open(OUT, "w") as f:
        f.write("{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in result.items()) + "\n}\n")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()