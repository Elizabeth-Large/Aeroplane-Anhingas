import csv
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pygame

CSV_IN = sys.argv[1] if len(sys.argv) > 1 else "BEST_COMBINED_dots.csv"
VIDEO_SIZE = (1920, 1080)
WINDOW_WIDTH = 1280
FPS = 30
PLOT_EVERY = 3
PAUSE_CHANGE = 15
TRAIL_RADIUS = 3
DOT_RADIUS = 7
BG = (0, 0, 0)
TRAIL = (0, 170, 0)
DOT = (0, 255, 0)


def load(path):
    frames = defaultdict(list)
    times = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            n = int(row["frame"])
            frames[n].append((int(row["x"]), int(row["y"])))
            times[n] = float(row["time_s"])
    return frames, times


def find_events(frames, first, last):
    events, run = {}, None
    for n in range(first + 1, last + 2):
        big = n <= last and abs(len(frames.get(n, [])) - len(frames.get(n - 1, []))) >= PAUSE_CHANGE
        if big and run is None:
            run = n
        elif not big and run is not None:
            end = n - 1
            events[end] = (run, len(frames.get(end, [])) - len(frames.get(run - 1, [])))
            run = None
    return events


def make_plot(frames, first, last, events):
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.canvas.manager.set_window_title("Number of parts over time")
    ns = np.arange(first, last + 1)
    counts = np.array([len(frames.get(n, [])) for n in ns])
    t = ns / FPS
    line, = ax.step([], [], where="post", color="tab:green")
    cursor = ax.axvline(t[0], color="grey", lw=1)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, max(counts.max(), 1) + 1)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("parts in frame")
    ax.grid(alpha=0.3)
    for end, (run, _) in events.items():
        ax.axvspan((run - 0.5) / FPS, (end + 0.5) / FPS, color="tab:red", alpha=0.25, lw=0)
    fig.tight_layout()
    plt.show(block=False)
    return fig, line, cursor, t, counts


def update_plot(fig, line, cursor, t, counts, first, frame, start):
    lo, hi = start - first, frame - first + 1
    line.set_data(t[lo:hi], counts[lo:hi])
    cursor.set_xdata([t[hi - 1]] * 2)
    fig.canvas.draw_idle()
    fig.canvas.flush_events()


def main():
    frames, times = load(CSV_IN)
    first, last = min(frames), max(frames)

    scale = WINDOW_WIDTH / VIDEO_SIZE[0]
    size = (WINDOW_WIDTH, int(VIDEO_SIZE[1] * scale))

    pygame.init()
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(CSV_IN)
    font = pygame.font.SysFont(None, 24)
    clock = pygame.time.Clock()
    events = find_events(frames, first, last)
    fig, line, cursor, t_all, counts = make_plot(frames, first, last, events)

    trail = pygame.Surface(size)
    frame, start, pstart, speed, paused, tick = first, first, first, 1, False, 0

    def to_screen(p):
        return int(p[0] * scale), int(p[1] * scale)

    def draw(n):
        for p in frames.get(n, []):
            pygame.draw.circle(trail, TRAIL, to_screen(p), TRAIL_RADIUS)

    def redraw_trail():
        trail.fill(BG)
        for n in range(start, frame + 1):
            draw(n)

    redraw_trail()
    running = True
    while running:
        changed = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_q, pygame.K_ESCAPE)):
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    frame = start = pstart = first
                    redraw_trail()
                elif e.key == pygame.K_c:
                    start = pstart = frame + 1
                    redraw_trail()
                elif e.key == pygame.K_UP:
                    speed = min(speed * 2, 32)
                elif e.key == pygame.K_DOWN:
                    speed = max(speed // 2, 1)
                elif e.key == pygame.K_RIGHT and frame < last:
                    frame += 1
                    draw(frame)
                elif e.key == pygame.K_LEFT and frame > first:
                    frame -= 1
                    start, pstart = min(start, frame), min(pstart, frame)
                    redraw_trail()
                changed = True

        if not paused:
            for _ in range(speed):
                if frame < last:
                    frame += 1
                    draw(frame)
                    if frame in events:
                        start = frame
                        redraw_trail()
                        paused = changed = True
                        break

        screen.blit(trail, (0, 0))
        for p in frames.get(frame, []):
            pygame.draw.circle(screen, DOT, to_screen(p), DOT_RADIUS)

        t = times.get(frame, frame / FPS)
        info = f"frame {frame}/{last}   t {t:.2f}s   parts {len(frames.get(frame, []))}   speed x{speed}" + ("   PAUSED" if paused else "")
        screen.blit(font.render(info, True, (255, 255, 255)), (10, 10))
        if paused and frame in events:
            run, total = events[frame]
            span = f"frames {run}-{frame}" if run < frame else f"frame {frame}"
            msg = f"parts changed by {total:+d} ({span})  -  screen cleared, press space to continue"
            screen.blit(font.render(msg, True, (255, 80, 80)), (10, 34))
        pygame.display.flip()

        tick += 1
        if changed or (not paused and tick % PLOT_EVERY == 0):
            if plt.fignum_exists(fig.number):
                update_plot(fig, line, cursor, t_all, counts, first, frame, pstart)
        clock.tick(FPS)

    pygame.quit()
    plt.close("all")


if __name__ == "__main__":
    main()