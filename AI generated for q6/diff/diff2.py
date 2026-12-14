"""
Play the difference between consecutive frames of a video,
optionally accumulating the differences over time (motion trails).

Edit the settings below, then run:
    python frame_diff.py

Controls while playing:
    Gain slider   drag to change gain live (works while paused too)
    Decay slider  how much of the old accumulation is kept each frame
                  100 = keep everything (pure running sum, never fades)
                  95  = trails fade out over roughly a second
                  0   = no memory (same as plain frame difference)
    q / Esc       quit
    space         pause / resume
    a             toggle accumulation on / off
    r             reset (clear) the accumulation
    s             toggle side-by-side (original | diff)
    + / -         nudge gain up / down by 0.5
"""
import cv2
import numpy as np

# ---- Settings ----
VIDEO = "BEST_COMBINED.mov"      # path to video file, or 0 for webcam
GAIN = 1.0               # starting gain (slider can change it live)
MAX_GAIN = 20.0          # top of the gain slider
ACCUMULATE = True        # True = add up differences over time
DECAY = 0.95             # starting decay, 0..1 (1.0 = never fade)
GRAY = False             # True = show diff in grayscale
SIDE_BY_SIDE = False     # True = show original next to diff
SAVE = None              # e.g. "diff.mp4" to also save output, or None
# ------------------

WINDOW = "Frame difference"
GAIN_SLIDER = "Gain x10"     # trackbars are integers, so 30 means 3.0
DECAY_SLIDER = "Decay %"     # 95 means 0.95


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

    side = SIDE_BY_SIDE
    accumulate = ACCUMULATE
    paused = False
    writer = None
    frame = raw_diff = None
    acc = None   # float32 running total of differences

    while True:
        new_frame = False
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
            decay = cv2.getTrackbarPos(DECAY_SLIDER, WINDOW) / 100
            if acc is None:
                acc = raw_diff.astype(np.float32)
            else:
                acc *= decay
                acc += raw_diff

        if raw_diff is not None:
            # read gain from the slider every loop, so it updates even when paused
            gain = cv2.getTrackbarPos(GAIN_SLIDER, WINDOW) / 10
            source = acc if accumulate else raw_diff
            diff = cv2.convertScaleAbs(source, alpha=gain)
            out = np.hstack([frame, diff]) if side else diff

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
        elif key == ord("s"):
            side = not side
        elif key == ord("a"):
            accumulate = not accumulate
            print(f"accumulate = {accumulate}")
        elif key == ord("r"):
            if acc is not None:
                acc[:] = 0
            print("accumulation reset")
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
