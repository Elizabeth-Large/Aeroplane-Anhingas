"""
Play the difference between consecutive frames of a video, accumulate it,
isolate the moving objects, and track the centre of each one as a path.
A grid shows every stage of the pipeline.

Edit the settings below, then run:
    python frame_diff.py

Grid panels (slider that affects each one in [brackets]):
    1 Original
    2 Frame diff x gain              [Gain]
    3 Accumulated x gain             [Gain, Decay]
    4 Blobs by size                  [Min area, Max area]
                                     green = kept, red = too small, blue = too big
    5 Output                         (panel 3 with only the green blobs left)
    6 Paths                          [Max jump, Min track, Min travel]
                                     blank screen with the dots of every real path.
                                     big green dot = object now, grey dot = detection
                                     that isn't (yet) part of a long enough path

How paths work:
    Each new centre is linked to the nearest path whose last dot is within
    "Max jump" pixels and was seen in the last MAX_GAP frames; otherwise it
    starts a new path. Short hidden pieces that end just before a shown path
    starts (within STITCH_GAP frames and STITCH_DIST px) are joined back on,
    so path starts near your hand aren't lost. Only paths with at least "Min track" dots that also
    cover at least "Min travel" pixels are drawn, so one-off noise dots and
    things that wobble on the spot (a hand) disappear.

Keys while playing:
    q / Esc   quit
    space     pause / resume (sliders still update while paused)
    v         switch between grid view and paths view only
    m         toggle object isolation on / off
    b         toggle boxes around kept objects
    h         show / hide the hidden (rejected) paths in dark grey
    a         toggle accumulation on / off
    r         reset (clear) the accumulation
    c         CUT: clear all paths and reset the accumulation (press at a scene cut)
    + / -     nudge gain up / down by 0.5
"""
import os
import sys
import threading

import cv2
import numpy as np

# ---- Settings ----
VIDEO = "BEST_COMBINED_v2.mov"   # path to video file, or 0 for webcam
GAIN = 9.8               # starting gain (slider can change it live)
MAX_GAIN = 20.0          # top of the gain slider
ACCUMULATE = True        # True = add up differences over time
DECAY = 0                # starting decay, 0..1 (1.0 = never fade)
GRAY = False             # True = compute diff in grayscale

ISOLATE = True           # True = keep only objects between MIN_AREA and MAX_AREA
THRESH = 125             # fixed: brightness (after gain) a pixel needs to count as object
MIN_AREA = 305           # objects smaller than this many pixels are removed
MAX_AREA = 5000          # objects bigger than this (hands, body) are removed
JOIN = 7                 # px; closes small gaps so one object isn't split up (0 = off)
BOXES = True             # draw a box around each kept object

MAX_JUMP = 80            # px; furthest a dot can be from the last one and still be the same path
MIN_TRACK = 6            # paths with fewer dots than this are treated as noise and hidden
MIN_TRAVEL = 200         # px; paths that cover less distance than this are hidden (e.g. a wobbling hand)
MAX_GAP = 5              # frames a path can go undetected and still be continued
STITCH_GAP = 15          # frames: a hidden piece that ended this soon before a shown path started...
STITCH_DIST = 250        # px: ...and this close to its first dot is joined on (recovers path starts)
SHOW_HIDDEN = False      # True = also draw hidden paths in dark grey (toggle with h)
DOT_RADIUS = 8           # size of the current centre dot, in video pixels
TRAIL_RADIUS = 4         # size of the past (trail) dots, in video pixels

HIDE_MESSAGES = ["Duplicate POC"]  # FFmpeg terminal messages to hide ([] = show everything)

GRID = True              # True = show all stages, False = paths view only
TILE_WIDTH = 640         # width of each panel in the grid
SAVE = None              # e.g. "diff.mp4" to also save what's shown, or None
# ------------------

WINDOW = "Frame difference"
GAIN_SLIDER = "Gain x10"     # trackbars are integers, so 30 means 3.0
DECAY_SLIDER = "Decay %"     # 95 means 0.95
AREA_SLIDER = "Min area"
MAX_AREA_SLIDER = "Max area"
JUMP_SLIDER = "Max jump"
TRACK_SLIDER = "Min track"
TRAVEL_SLIDER = "Min travel"


def hide_stderr_lines(patterns):
    """FFmpeg (inside OpenCV) prints warnings straight to stderr from C code,
    so Python can't silence them normally. This reroutes stderr through a pipe
    and passes every line on to the terminal EXCEPT ones containing a pattern."""
    pats = [p.encode() for p in patterns]
    sys.stderr.flush()
    real_stderr = os.dup(2)               # keep a handle on the real terminal
    read_end, write_end = os.pipe()
    os.dup2(write_end, 2)                 # everything written to stderr now goes into the pipe
    os.close(write_end)

    def reader():
        buf = b""
        while True:
            chunk = os.read(read_end, 4096)
            if not chunk:
                break
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                if not any(p in line for p in pats):
                    os.write(real_stderr, line + b"\n")

    threading.Thread(target=reader, daemon=True).start()


class Tracker:
    """Links centres frame to frame into paths."""

    def __init__(self):
        self.paths = []      # each path: {"pts": [(x, y), ...], "last": frame number}
        self.frame = 0

    def clear(self):
        self.paths = []

    def update(self, centres, max_jump):
        """Add this frame's centres. Returns the path each centre was put on."""
        self.frame += 1
        used = set()
        result = []
        for c in centres:
            best, best_d = None, max_jump
            for i, p in enumerate(self.paths):
                if i in used or self.frame - p["last"] > MAX_GAP:
                    continue
                lx, ly = p["pts"][-1]
                d = ((c[0] - lx) ** 2 + (c[1] - ly) ** 2) ** 0.5
                if d <= best_d:
                    best, best_d = i, d
            if best is None:
                self.paths.append({"pts": [c], "start": self.frame, "last": self.frame})
                best = len(self.paths) - 1
            else:
                self.paths[best]["pts"].append(c)
                self.paths[best]["last"] = self.frame
            used.add(best)
            result.append(self.paths[best])
        return result

    def good(self, min_track, min_travel):
        """Paths long enough (dots) AND that cover enough ground (px) to be real."""
        out = []
        for p in self.paths:
            if len(p["pts"]) < min_track:
                continue
            xs, ys = zip(*p["pts"])
            span = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5
            if span >= min_travel:
                out.append(p)

        # stitch: a hidden piece that ended just before a shown path began, near
        # its first dot, is probably that path's start (e.g. broken up near a hand)
        good_ids = {id(p) for p in out}
        changed = True
        while changed:
            changed = False
            for h in self.paths:
                if id(h) in good_ids:
                    continue
                for g in out:
                    gap = g["start"] - h["last"]
                    # -2 allows a couple of frames' overlap (a frame diff briefly
                    # shows both the old and new position of an object)
                    if h["start"] < g["start"] and -2 <= gap <= STITCH_GAP:
                        (hx, hy), (gx, gy) = h["pts"][-1], g["pts"][0]
                        if ((hx - gx) ** 2 + (hy - gy) ** 2) ** 0.5 <= STITCH_DIST:
                            out.append(h)
                            good_ids.add(id(h))
                            changed = True
                            break
        return out


def find_objects(img, thresh, min_area, max_area, join=JOIN):
    """Group bright pixels into blobs and sort them by size.
    Returns (keep_mask, small_mask, big_mask, boxes, centres)."""
    bright = img.max(axis=2)                       # brightest channel per pixel
    _, mask = cv2.threshold(bright, thresh, 255, cv2.THRESH_BINARY)
    if join > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((join, join), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (area >= min_area) & (area <= max_area)
    big = area > max_area
    keep[0] = big[0] = False                       # label 0 is the background
    keep_mask = keep[labels]                       # True where pixel is in a kept blob
    big_mask = big[labels]                         # too big (hand / body)
    small_mask = (labels > 0) & ~keep_mask & ~big_mask   # too small (noise)
    idx = np.nonzero(keep)[0]
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in idx]
    centres = [(int(round(centroids[i][0])), int(round(centroids[i][1]))) for i in idx]
    return keep_mask, small_mask, big_mask, boxes, centres


def draw_boxes(img, boxes):
    for x, y, w, h in boxes:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)


def draw_dots(img, pts, radius, colour, outline=False):
    for cx, cy in pts:
        if outline:
            cv2.circle(img, (cx, cy), radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), radius, colour, -1, cv2.LINE_AA)


def label(tile, text):
    """Write a caption with a dark background on the top-left of a tile."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(tile, (0, 0), (tw + 12, th + 12), (40, 40, 40), -1)
    cv2.putText(tile, text, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def make_grid(tiles, width=TILE_WIDTH, cols=3):
    """tiles: list of (image, caption). Resizes each and arranges them in a grid."""
    h0, w0 = tiles[0][0].shape[:2]
    height = int(h0 * width / w0)
    cells = []
    for img, text in tiles:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cell = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(cell, (0, 0), (width - 1, height - 1), (80, 80, 80), 1)
        cells.append(label(cell, text))
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def render(frame, raw_diff, acc, gain, decay, min_area, max_area, max_jump, min_track,
           min_travel, accumulate, isolate, boxes_on, grid, tracker, new_frame, cuts=0,
           show_hidden=SHOW_HIDDEN):
    """Build every stage of the pipeline and return the image to show.
    Centres are added to the tracker only when new_frame is True."""
    diff_view = cv2.convertScaleAbs(raw_diff, alpha=gain)
    acc_view = cv2.convertScaleAbs(acc, alpha=gain)
    source = acc_view if accumulate else diff_view

    keep_mask, small_mask, big_mask, boxes, centres = find_objects(
        source, THRESH, min_area, max_area)
    if new_frame:
        tracker.last_assign = list(zip(centres, tracker.update(centres, max_jump)))
    assign = getattr(tracker, "last_assign", [])

    if isolate:
        output = source * keep_mask[..., None].astype(np.uint8)
        if boxes_on:
            draw_boxes(output, boxes)
    else:
        output = source.copy()

    # make dots big enough to see when the panel is shrunk in the grid
    scale = max(1, source.shape[1] // TILE_WIDTH) if grid else 1
    good = tracker.good(min_track, min_travel)
    good_ids = {id(p) for p in good}
    paths_view = np.zeros_like(frame)     # blank canvas, same size as the video
    if show_hidden:
        for p in tracker.paths:
            if id(p) not in good_ids:
                draw_dots(paths_view, p["pts"], TRAIL_RADIUS * scale, (70, 70, 70))
    for p in good:
        draw_dots(paths_view, p["pts"], TRAIL_RADIUS * scale, (0, 200, 0))
    for c, p in assign:                   # current detections
        if id(p) in good_ids:
            draw_dots(paths_view, [c], DOT_RADIUS * scale, (0, 255, 0), outline=True)
        else:
            draw_dots(paths_view, [c], TRAIL_RADIUS * scale, (120, 120, 120))

    if not grid:
        return paths_view

    # thicken rejected specks so they stay visible when the panel is shrunk
    small_show = cv2.dilate(small_mask.astype(np.uint8),
                            np.ones((2 * scale + 1, 2 * scale + 1), np.uint8)).astype(bool)
    blobs = np.zeros_like(source)
    blobs[small_show] = (0, 0, 255)     # red = too small
    blobs[big_mask] = (255, 120, 0)     # blue = too big
    blobs[keep_mask] = (0, 255, 0)      # green = kept

    n_pts = sum(len(p["pts"]) for p in good)
    src_name = "3 Accumulated" if accumulate else "3 (accumulation OFF)"
    tiles = [
        (frame, f"1 Original  [cuts {cuts}, press c to cut]"),
        (diff_view, f"2 Frame diff x gain  [Gain {gain:.1f}]"),
        (acc_view, f"{src_name} x gain  [Decay {decay:.2f}]"),
        (blobs, f"4 Blobs {min_area}-{max_area}px: green kept, red small, blue big"),
        (output, "5 Output" + ("" if isolate else "  (isolation OFF)")),
        (paths_view, f"6 Paths: {len(good)} shown, {len(tracker.paths) - len(good)} hidden"
                     f"  [jump {max_jump}, min {min_track}, travel {min_travel}]"),
    ]
    return make_grid(tiles)


def main():
    if HIDE_MESSAGES:
        hide_stderr_lines(HIDE_MESSAGES)
    cuts = 0

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = max(1, int(1000 / fps))

    ok, prev = cap.read()
    if not ok:
        raise SystemExit("Video has no frames")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar(GAIN_SLIDER, WINDOW, int(GAIN * 10), int(MAX_GAIN * 10), lambda v: None)
    cv2.createTrackbar(DECAY_SLIDER, WINDOW, int(DECAY * 100), 100, lambda v: None)
    cv2.createTrackbar(AREA_SLIDER, WINDOW, MIN_AREA, 5000, lambda v: None)
    cv2.createTrackbar(MAX_AREA_SLIDER, WINDOW, MAX_AREA, 50000, lambda v: None)
    cv2.createTrackbar(JUMP_SLIDER, WINDOW, MAX_JUMP, 500, lambda v: None)
    cv2.createTrackbar(TRACK_SLIDER, WINDOW, MIN_TRACK, 50, lambda v: None)
    cv2.createTrackbar(TRAVEL_SLIDER, WINDOW, MIN_TRAVEL, 1500, lambda v: None)

    accumulate = ACCUMULATE
    isolate = ISOLATE
    boxes_on = BOXES
    show_hidden = SHOW_HIDDEN
    grid = GRID
    paused = False
    writer = None
    frame = raw_diff = None
    acc = None   # float32 running total of differences
    tracker = Tracker()

    while True:
        new_frame = False
        decay = cv2.getTrackbarPos(DECAY_SLIDER, WINDOW) / 100

        if not paused:
            ok, frame = cap.read()
            if not ok:
                break

            if GRAY:
                d = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY))
                raw_diff = cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)
            else:
                raw_diff = cv2.absdiff(frame, prev)
            prev = frame
            new_frame = True

            if acc is None:
                acc = raw_diff.astype(np.float32)
            else:
                # accumulate: acc = acc * decay + diff
                acc *= decay
                acc += raw_diff

        if raw_diff is not None:
            out = render(
                frame, raw_diff, acc,
                gain=cv2.getTrackbarPos(GAIN_SLIDER, WINDOW) / 10,
                decay=decay,
                min_area=cv2.getTrackbarPos(AREA_SLIDER, WINDOW),
                max_area=cv2.getTrackbarPos(MAX_AREA_SLIDER, WINDOW),
                max_jump=cv2.getTrackbarPos(JUMP_SLIDER, WINDOW),
                min_track=max(1, cv2.getTrackbarPos(TRACK_SLIDER, WINDOW)),
                min_travel=cv2.getTrackbarPos(TRAVEL_SLIDER, WINDOW),
                accumulate=accumulate, isolate=isolate,
                boxes_on=boxes_on, grid=grid,
                tracker=tracker, new_frame=new_frame,   # only track once per frame, not while paused
                show_hidden=show_hidden,
                cuts=cuts,
            )

            if SAVE and new_frame:
                if writer is None or writer_size != out.shape[:2]:
                    if writer is not None:
                        writer.release()
                    h, w = out.shape[:2]
                    writer_size = (h, w)
                    writer = cv2.VideoWriter(SAVE, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(out)

            cv2.imshow(WINDOW, out)

        key = cv2.waitKey(delay if not paused else 30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("v"):
            grid = not grid
        elif key == ord("m"):
            isolate = not isolate
        elif key == ord("b"):
            boxes_on = not boxes_on
        elif key == ord("h"):
            show_hidden = not show_hidden
        elif key == ord("a"):
            accumulate = not accumulate
        elif key == ord("r"):
            if acc is not None:
                acc[:] = 0
        elif key == ord("c"):
            # manual cut: wipe the paths and start accumulating fresh
            tracker.clear()
            if acc is not None:
                acc[:] = 0
            cuts += 1
            print(f"cut {cuts}: paths cleared", flush=True)
        elif key in (ord("+"), ord("=")):
            pos = min(int(MAX_GAIN * 10), cv2.getTrackbarPos(GAIN_SLIDER, WINDOW) + 5)
            cv2.setTrackbarPos(GAIN_SLIDER, WINDOW, pos)
        elif key == ord("-"):
            pos = max(0, cv2.getTrackbarPos(GAIN_SLIDER, WINDOW) - 5)
            cv2.setTrackbarPos(GAIN_SLIDER, WINDOW, pos)

        # stop if the window was closed with the X button
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()