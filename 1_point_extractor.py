import csv
import os
import sys
import threading

import cv2
import numpy as np

VIDEO = "BEST_COMBINED.mov"
CSV_OUT = os.path.splitext(VIDEO)[0] + "_dots.csv"
GAIN = 9.8
DECAY = 0
THRESH = 125
MIN_AREA = 305
JOIN = 7
DOT_RADIUS = 8
TRAIL_RADIUS = 4
TILE_WIDTH = 640
HIDE_MESSAGES = ["Duplicate POC"]

WINDOW = "Frame difference"


def hide_stderr_lines(patterns):
    pats = [p.encode() for p in patterns]
    sys.stderr.flush()
    real = os.dup(2)
    r, w = os.pipe()
    os.dup2(w, 2)
    os.close(w)

    def reader():
        buf = b""
        while chunk := os.read(r, 4096):
            *lines, buf = (buf + chunk).split(b"\n")
            for line in lines:
                if not any(p in line for p in pats):
                    os.write(real, line + b"\n")

    threading.Thread(target=reader, daemon=True).start()


def find_objects(img, min_area):
    _, mask = cv2.threshold(img.max(axis=2), THRESH, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((JOIN, JOIN), np.uint8))
    _, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = area >= min_area
    keep[0] = False
    return [(int(round(cents[i][0])), int(round(cents[i][1])), int(area[i]))
            for i in np.nonzero(keep)[0]]


def dot(img, x, y, r, colour, outline=False):
    if outline:
        cv2.circle(img, (x, y), r + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r, colour, -1, cv2.LINE_AA)


def label(tile, text):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(tile, (0, 0), (tw + 12, th + 12), (40, 40, 40), -1)
    cv2.putText(tile, text, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def make_grid(tiles, cols=2):
    h0, w0 = tiles[0][0].shape[:2]
    size = (TILE_WIDTH, int(h0 * TILE_WIDTH / w0))
    cells = []
    for img, text in tiles:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cells.append(label(cv2.resize(img, size, interpolation=cv2.INTER_AREA), text))
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])


def render(frame, acc, gain, min_area, trail, grid, cuts):
    objs = find_objects(cv2.convertScaleAbs(acc, alpha=gain), min_area)

    s = max(1, frame.shape[1] // TILE_WIDTH) if grid else 1
    centre_view = np.zeros_like(frame)
    for x, y in trail:
        dot(centre_view, x, y, TRAIL_RADIUS * s, (0, 200, 0))
    for x, y, *_ in objs:
        dot(centre_view, x, y, DOT_RADIUS * s, (0, 255, 0), outline=True)

    if not grid:
        return centre_view, objs

    return make_grid([
        (frame, f"Original  [cuts {cuts}]"),
        (centre_view, f"Centre  {len(trail)} pts  {len(objs)} now"),
    ]), objs


def main():
    hide_stderr_lines(HIDE_MESSAGES)

    cap = cv2.VideoCapture(VIDEO)
    ok, prev = cap.read()
    if not ok:
        raise SystemExit(f"Could not read video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Gain x10", WINDOW, int(GAIN * 10), 200, lambda v: None)
    cv2.createTrackbar("Decay %", WINDOW, int(DECAY * 100), 100, lambda v: None)
    cv2.createTrackbar("Min area", WINDOW, MIN_AREA, 5000, lambda v: None)

    f = open(CSV_OUT, "w", newline="")
    out_csv = csv.writer(f)
    out_csv.writerow(["frame", "time_s", "x", "y", "area"])

    frame_no, cuts, paused, grid = 0, 0, False, True
    frame = raw_diff = acc = None
    trail = []

    while True:
        gain = cv2.getTrackbarPos("Gain x10", WINDOW) / 10
        decay = cv2.getTrackbarPos("Decay %", WINDOW) / 100
        min_area = cv2.getTrackbarPos("Min area", WINDOW)

        new_frame = not paused
        if new_frame:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            raw_diff = cv2.absdiff(frame, prev)
            prev = frame
            acc = raw_diff.astype(np.float32) if acc is None else acc * decay + raw_diff

        view, objs = render(frame, acc, gain, min_area, trail, grid, cuts)
        if new_frame:
            for x, y, area in objs:
                trail.append((x, y))
                out_csv.writerow([frame_no, f"{frame_no / fps:.4f}", x, y, area])
            f.flush()
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(30 if paused else max(1, int(1000 / fps))) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("v"):
            grid = not grid
        elif key == ord("c"):
            trail.clear()
            acc[:] = 0
            cuts += 1

    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {CSV_OUT}")


if __name__ == "__main__":
    main()