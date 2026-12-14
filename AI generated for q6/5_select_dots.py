import csv
import os
import sys

import numpy as np
import pygame

OUT_DIR = "runs_fixed_filtered"
VIDEO_SIZE = (1920, 1080)
WINDOW_WIDTH = 1280
RADIUS = 6
RED = (220, 50, 50)
GREEN = (0, 220, 0)
BOX = (255, 255, 255)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python select_dots.py runs_fixed/run2a.csv")
    path = sys.argv[1]

    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    scale = WINDOW_WIDTH / VIDEO_SIZE[0]
    size = (WINDOW_WIDTH, int(VIDEO_SIZE[1] * scale))
    xi, yi = header.index("x"), header.index("y")
    pts = np.array([(float(r[xi]) * scale, float(r[yi]) * scale) for r in rows]).reshape(-1, 2)
    selected = np.zeros(len(rows), dtype=bool)

    pygame.init()
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(path)
    font = pygame.font.SysFont(None, 24)
    clock = pygame.time.Clock()

    drag_start, status = None, ""
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_q, pygame.K_ESCAPE)):
                running = False
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                drag_start = e.pos
            elif e.type == pygame.MOUSEBUTTONUP and drag_start and e.button == 1:
                (x0, y0), (x1, y1) = drag_start, e.pos
                inside = ((pts[:, 0] >= min(x0, x1)) & (pts[:, 0] <= max(x0, x1)) &
                          (pts[:, 1] >= min(y0, y1)) & (pts[:, 1] <= max(y0, y1)))
                selected[inside] = ~selected[inside]
                drag_start = None
                status = ""
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_a:
                    selected[:] = True
                elif e.key == pygame.K_c:
                    selected[:] = False
                elif e.key == pygame.K_s:
                    os.makedirs(OUT_DIR, exist_ok=True)
                    out = os.path.join(OUT_DIR, os.path.basename(path))
                    with open(out, "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(header)
                        w.writerows(r for r, keep in zip(rows, selected) if keep)
                    status = f"saved {selected.sum()} dots to {out}"
                    print(status)

        screen.fill((0, 0, 0))
        for (x, y), sel in zip(pts, selected):
            pygame.draw.circle(screen, GREEN if sel else RED, (int(x), int(y)), RADIUS)

        if drag_start:
            mx, my = pygame.mouse.get_pos()
            rect = pygame.Rect(min(drag_start[0], mx), min(drag_start[1], my),
                               abs(mx - drag_start[0]), abs(my - drag_start[1]))
            pygame.draw.rect(screen, BOX, rect, 1)

        info = f"{selected.sum()}/{len(rows)} selected   drag: flip   a: all   c: none   s: save"
        screen.blit(font.render(info, True, (255, 255, 255)), (10, 10))
        if status:
            screen.blit(font.render(status, True, GREEN), (10, 34))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()