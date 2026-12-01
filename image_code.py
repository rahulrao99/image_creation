# Love in Code — particle line-art reveal of a photo
# pip install pygame opencv-python numpy
# Put your photo next to this file as love.jpg, then: python love_in_code.py
# Set RECORD = True to also save the animation as love_in_code.mp4

import math
import random

import cv2
import numpy as np
import pygame

# ---------------- settings you may want to change ----------------
IMAGE = "love.jpg"
MESSAGE = "May Your Love Never End"
CROP = (0.14, 0.15, 0.78, 0.90)   # left, top, right, bottom (fractions of the photo)
EDGE_LOW, EDGE_HIGH = 25, 75      # lower = more detail, higher = cleaner lines
MIN_LINE = 50                     # drop edge fragments smaller than this (pixels)
MAX_PARTICLES = 10000
TRIM_BOTTOM = 0.13                # hide lines in the bottom 13% (T-shirt logo)
SUBJECT_ONLY = True               # cut out the people, ignore background lines
INTRO_TEXT = "Something special for you..."   # small line above the button
BUTTON_TEXT = "Click Me"
RECORD = False                    # True -> also writes love_in_code.mp4
FONT_FILE = None                  # path to a .ttf, or None to use Georgia italic
# -----------------------------------------------------------------

W, H = 720, 1000                  # 1080, 1500 for a sharper recorded video
U = W / 720                       # layout scale
BG = (8, 5, 15)
FPS = 60
WAIT, DRAW, TEXT, FINAL = 3, 10, 3, 3          # seconds per phase
COLORS = [(255, 165, 205), (205, 165, 255), (145, 210, 255),
          (255, 215, 175), (255, 190, 225)]
random.seed(42)
np.random.seed(42)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Love in Code")
clock = pygame.time.Clock()


# ---------- 1. photo -> line art -> target points ----------
def edge_points(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Couldn't read {path}")
    h, w = img.shape[:2]
    l, t, r, b = CROP
    img = img[int(h * t):int(h * b), int(w * l):int(w * r)]
    img = cv2.resize(img, None, fx=900 / img.shape[1], fy=900 / img.shape[1])

    ih, iw = img.shape[:2]

    # keep only the people: GrabCut inside a box, then fill holes and pad a bit
    keep = np.full((ih, iw), 255, np.uint8)
    if SUBJECT_ONLY:
        m = np.zeros((ih, iw), np.uint8)
        box = (int(iw * 0.02), int(ih * 0.08), int(iw * 0.96), int(ih * 0.92))
        cv2.grabCut(img, m, box, np.zeros((1, 65)), np.zeros((1, 65)), 6,
                    cv2.GC_INIT_WITH_RECT)
        keep = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
        keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(keep)
        big_parts = np.where(st[:, 4] >= 0.03 * ih * iw)[0][1:]   # each person
        keep = np.isin(lab, big_parts).astype(np.uint8) * 255
        keep = cv2.dilate(keep, np.ones((25, 25), np.uint8))
        flood = keep.copy()
        cv2.floodFill(flood, np.zeros((ih + 2, iw + 2), np.uint8), (0, 0), 255)
        keep |= cv2.bitwise_not(flood)

    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(3.0, (8, 8)).apply(g)          # even out dark lighting
    for _ in range(2):
        g = cv2.bilateralFilter(g, 9, 50, 50)          # smooth skin, keep outlines
    g = cv2.GaussianBlur(g, (3, 3), 0)
    edges = cv2.bitwise_and(cv2.Canny(g, EDGE_LOW, EDGE_HIGH), keep)
    edges[:4, :] = edges[-4:, :] = 0
    edges[:, :4] = edges[:, -4:] = 0
    edges[int(ih * (1 - TRIM_BOTTOM)):, :] = 0

    # remove tiny specks so only real lines stay
    n, lab, st, _ = cv2.connectedComponentsWithStats(edges, 8)
    big = np.where(st[:, cv2.CC_STAT_AREA] >= MIN_LINE)[0][1:]
    edges = np.isin(lab, big)

    ys, xs = np.nonzero(edges)
    pts = np.stack([xs, ys], 1).astype(float)
    if len(pts) > MAX_PARTICLES:
        pts = pts[np.random.choice(len(pts), MAX_PARTICLES, replace=False)]

    # fit into the canvas below the text band
    top = 140 * U
    scale = min((W - 30 * U) / iw, (H - top - 30 * U) / ih)
    ox = (W - iw * scale) / 2
    oy = top + (H - top - 30 * U - ih * scale) / 2
    pts[:, 0] = pts[:, 0] * scale + ox
    pts[:, 1] = pts[:, 1] * scale + oy
    return pts


targets = edge_points(IMAGE)
N = len(targets)

start = np.column_stack([np.random.uniform(0, W, N), np.random.uniform(0, H, N)])
delay = np.random.uniform(0, DRAW * 0.55, N)          # staggered arrival
travel = np.random.uniform(DRAW * 0.25, DRAW * 0.45, N)
cols = [random.choice(COLORS) for _ in range(N)]
phase = np.random.uniform(0, math.tau, N)
sizes = np.random.choice([1, 2, 2], N)       # 1 = dot, 2 = small glitter blob

stars = [(random.uniform(0, W), random.uniform(0, H), random.uniform(0, math.tau))
         for _ in range(int(140 * U * U))]


R = max(2, round(2 * U))           # particle size

if FONT_FILE:
    font = pygame.font.Font(FONT_FILE, int(42 * U))
else:
    font = pygame.font.SysFont("georgia", int(42 * U), italic=True)

small_font = (pygame.font.Font(FONT_FILE, int(28 * U)) if FONT_FILE
              else pygame.font.SysFont("georgia", int(28 * U), italic=True))
btn_font = (pygame.font.Font(FONT_FILE, int(34 * U)) if FONT_FILE
            else pygame.font.SysFont("georgia", int(34 * U), italic=True))
BTN = pygame.Rect(0, 0, int(260 * U), int(80 * U))
BTN.center = (W // 2, H // 2 + int(40 * U))


def draw_heart(surf, cx, cy, size, color):
    """Small heart made of two circles and a triangle (no emoji font needed)."""
    r = size // 2
    pygame.draw.circle(surf, color, (cx - r // 2 - 1, cy - r // 3), r // 2 + 1)
    pygame.draw.circle(surf, color, (cx + r // 2 + 1, cy - r // 3), r // 2 + 1)
    pygame.draw.polygon(surf, color, [(cx - r - 1, cy - r // 4),
                                      (cx + r + 1, cy - r // 4), (cx, cy + r)])


def draw_start_screen(now, hover):
    pulse = 0.5 + 0.5 * math.sin(now * 3)
    # glow rings around the button
    glow = pygame.Surface((W, H), pygame.SRCALPHA)
    for i in range(6, 0, -1):
        g = BTN.inflate(int((i * 10 + pulse * 12) * U), int((i * 10 + pulse * 12) * U))
        pygame.draw.rect(glow, (255, 150, 200, 10 + 4 * (6 - i)), g,
                         border_radius=g.height // 2)
    screen.blit(glow, (0, 0))
    base = (255, 140, 190) if hover else (230, 110, 170)
    pygame.draw.rect(screen, base, BTN, border_radius=BTN.height // 2)
    pygame.draw.rect(screen, (255, 215, 235), BTN, int(2 * U),
                     border_radius=BTN.height // 2)
    label = btn_font.render(BUTTON_TEXT, True, (255, 255, 255))
    hs = int(26 * U)
    total_w = label.get_width() + hs + int(12 * U)
    x0 = BTN.centerx - total_w // 2
    screen.blit(label, (x0, BTN.centery - label.get_height() // 2))
    beat = 1 + 0.15 * abs(math.sin(now * 4))
    draw_heart(screen, x0 + label.get_width() + int(12 * U) + hs // 2,
               BTN.centery, int(hs * beat), (255, 255, 255))
    intro = small_font.render(INTRO_TEXT, True, (235, 205, 230))
    screen.blit(intro, (W // 2 - intro.get_width() // 2, BTN.top - int(90 * U)))


writer = None
if RECORD:
    writer = cv2.VideoWriter("love_in_code.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

TOTAL = WAIT + DRAW + TEXT + FINAL
frame = 0
started_at = None        # frame number when the button was clicked
running = True
while running:
    now = frame / FPS
    hover = started_at is None and BTN.collidepoint(pygame.mouse.get_pos())
    for e in pygame.event.get():
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            running = False
        elif started_at is None and (
                (e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and BTN.collidepoint(e.pos))
                or (e.type == pygame.KEYDOWN and e.key in (pygame.K_RETURN, pygame.K_SPACE))):
            started_at = frame
    if RECORD and started_at is None and now >= 2.5:
        started_at = frame       # auto "click" in the recorded video
    try:
        pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if hover else pygame.SYSTEM_CURSOR_ARROW)
    except pygame.error:
        pass                     # some systems can't change the cursor

    screen.fill(BG)
    t = 0 if started_at is None else (frame - started_at) / FPS
    tw_time = now                # stars keep twinkling on every screen

    # background twinkle
    for sx, sy, sp in stars:
        a = 0.5 + 0.5 * math.sin(tw_time * 2 + sp)
        c = int(60 + 120 * a)
        screen.set_at((int(sx), int(sy)), (c, c, c + 20 if c < 235 else 255))

    if started_at is None:
        draw_start_screen(now, hover)
    # particles
    elif t < WAIT:
        # floating dust before the drawing starts
        for i in range(0, N, 3):
            a = (0.4 + 0.6 * abs(math.sin(t * 1.5 + phase[i]))) * min(1, t / 1.0)   # fade in
            c = tuple(int(v * a) for v in cols[i])
            screen.set_at((int(start[i, 0]), int(start[i, 1])), c)
    else:
        dt = t - WAIT
        p = np.clip((dt - delay) / travel, 0, 1)
        k = 1 - (1 - p) ** 3
        pos = start + (targets - start) * k[:, None]
        for i in range(N):
            if p[i] <= 0 and i % 3:
                continue
            tw = 0.85 + 0.25 * math.sin(t * 4 + phase[i])
            c = tuple(min(255, int(v * tw)) for v in cols[i])
            x, y = pos[i]
            if sizes[i] == 1:
                pygame.draw.rect(screen, c, (int(x), int(y), R, R))
            else:
                pygame.draw.circle(screen, c, (int(x), int(y)), R)

    # typewriter text
    if started_at is not None and t >= WAIT + DRAW:
        tt = t - WAIT - DRAW
        nchar = min(len(MESSAGE), int(len(MESSAGE) * tt / (TEXT * 0.8)) + 1)
        surf = font.render(MESSAGE[:nchar], True, (245, 215, 235))
        full_w = font.size(MESSAGE)[0]
        screen.blit(surf, ((W - full_w) // 2, int(70 * U)))

    pygame.display.flip()
    if writer is not None:
        arr = pygame.surfarray.array3d(screen).swapaxes(0, 1)
        writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

    frame += 1
    if RECORD and started_at is not None and t >= TOTAL:
        running = False          # finished recording; live window keeps sparkling
    if not RECORD:
        clock.tick(FPS)

if writer is not None:
    writer.release()
pygame.quit()
