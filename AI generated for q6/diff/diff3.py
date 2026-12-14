"""
Play the difference between consecutive frames of a video, accumulate it,
and isolate the large moving objects. A grid shows every stage of the
pipeline so you can see what each slider does.

Edit the settings below, then run:
    python frame_diff.py

Grid panels (slider that affects each one in [brackets]):
    1 Original
    2 Frame diff x gain              [Gain]
    3 Accumulated x gain             [Gain, Decay]
    4 Threshold mask                 [Thresh]   (white = bright enough)
    5 Blobs by size                  [Min area] (green = kept, red = too small)
    6 Output                         (panel 3 with only the green blobs left)

Keys while playing:
    q / Esc   quit
    space     pause / resume (sliders still update while paused)
    v         switch between grid view and output only
    m         toggle object isolation on / off
    b         toggle boxes around kept objects
    a         toggle accumulation on / off
    r         reset (clear) the accumulation
    + / -     nudge gain up / down by 0.5
"""
import cv2
import numpy as np

# ---- Settings ----
VIDEO = "BEST_COMBINED.mov"      # path to video file, or 0 for webcam
GAIN = 9.8               # starting gain (slider can change it live)
MAX_GAIN = 20.0          # top of the gain slider
ACCUMULATE = True        # True = add up differences over time
DECAY = 0             # starting decay, 0..1 (1.0 = never fade)
GRAY = False             # True = compute diff in grayscale

ISOLATE = True           # True = keep only objects bigger than MIN_AREA
THRESH = 125             # 0..255 brightness (after gain) to count as "object"
MIN_AREA = 305           # objects smaller than this many pixels are removed
JOIN = 7                 # px; closes small gaps so one object isn't split up (0 = off)
BOXES = True             # draw a box around each kept object

GRID = True              # True = show all stages, False = output only
TILE_WIDTH = 640         # width of each panel in the grid
SAVE = None              # e.g. "diff.mp4" to also save what's shown, or None
# ------------------

WINDOW = "Frame difference"
GAIN_SLIDER = "Gain x10"     # trackbars are integers, so 30 means 3.0
DECAY_SLIDER = "Decay %"     # 95 means 0.95
THRESH_SLIDER = "Thresh"
AREA_SLIDER = "Min area"


def find_objects(img, thresh, min_area, join=JOIN):
    """Threshold img, group bright pixels into blobs, and sort them by size.
    Returns (mask, keep_mask, reject_mask, boxes)."""
    bright = img.max(axis=2)                       # brightest channel per pixel
    _, mask = cv2.threshold(bright, thresh, 255, cv2.THRESH_BINARY)
    if join > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((join, join), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False                                # label 0 is the background
    keep_mask = keep[labels]                       # True where pixel is in a big blob
    reject_mask = (labels > 0) & ~keep_mask        # bright but too small
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in np.nonzero(keep)[0]]
    return mask, keep_mask, reject_mask, boxes


def draw_boxes(img, boxes):
    for x, y, w, h in boxes:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)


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


def render(frame, raw_diff, acc, gain, decay, thresh, min_area,
           accumulate, isolate, boxes_on, grid):
    """Build every stage of the pipeline and return the image to show."""
    diff_view = cv2.convertScaleAbs(raw_diff, alpha=gain)
    acc_view = cv2.convertScaleAbs(acc, alpha=gain)
    source = acc_view if accumulate else diff_view

    mask, keep_mask, reject_mask, boxes = find_objects(source, thresh, min_area)

    if isolate:
        output = source * keep_mask[..., None].astype(np.uint8)
        if boxes_on:
            draw_boxes(output, boxes)
    else:
        output = source.copy()

    if not grid:
        return output

    # thicken rejected specks so they stay visible when the panel is shrunk
    scale = max(1, source.shape[1] // TILE_WIDTH)
    reject_show = cv2.dilate(reject_mask.astype(np.uint8),
                             np.ones((2 * scale + 1, 2 * scale + 1), np.uint8)).astype(bool)
    blobs = np.zeros_like(source)
    blobs[reject_show] = (0, 0, 255)    # red = too small
    blobs[keep_mask] = (0, 255, 0)      # green = kept

    src_name = "3 Accumulated" if accumulate else "3 (accumulation OFF)"
    tiles = [
        (frame, "1 Original"),
        (diff_view, f"2 Frame diff x gain  [Gain {gain:.1f}]"),
        (acc_view, f"{src_name} x gain  [Decay {decay:.2f}]"),
        (mask, f"4 Threshold mask  [Thresh {thresh}]"),
        (blobs, f"5 Blobs: green kept, red < {min_area}px  ({len(boxes)} kept)"),
        (output, "6 Output" + ("" if isolate else "  (isolation OFF)")),
    ]
    return make_grid(tiles)


def main():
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
    cv2.createTrackbar(THRESH_SLIDER, WINDOW, THRESH, 255, lambda v: None)
    cv2.createTrackbar(AREA_SLIDER, WINDOW, MIN_AREA, 5000, lambda v: None)

    accumulate = ACCUMULATE
    isolate = ISOLATE
    boxes_on = BOXES
    grid = GRID
    paused = False
    writer = None
    frame = raw_diff = None
    acc = None   # float32 running total of differences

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

            # accumulate: acc = acc * decay + diff
            if acc is None:
                acc = raw_diff.astype(np.float32)
            else:
                acc *= decay
                acc += raw_diff

        if raw_diff is not None:
            out = render(
                frame, raw_diff, acc,
                gain=cv2.getTrackbarPos(GAIN_SLIDER, WINDOW) / 10,
                decay=decay,
                thresh=cv2.getTrackbarPos(THRESH_SLIDER, WINDOW),
                min_area=cv2.getTrackbarPos(AREA_SLIDER, WINDOW),
                accumulate=accumulate, isolate=isolate,
                boxes_on=boxes_on, grid=grid,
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
        elif key == ord("a"):
            accumulate = not accumulate
        elif key == ord("r"):
            if acc is not None:
                acc[:] = 0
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