"""Reel 19 (chemo) - pre-rendered opening, reel 0 -> 16.30 s, used by the kit as a "panel" with "nozoom".
  0.00 IV drip B-roll (old film)            "Chemotherapy"
  0.62 whip-pan to the nurse, freeze, push  "Jallianwala Bagh ke"
  1.55 nurse face morphs into General Dyer  "General Dyer ki tarah hai"
  2.95 Dyer burns away through the painting's smoke (luma wipe)
  3.45 painting: pull out, pan to the fallen man   "...dekhti hi nahi kisko maar rahi hai"
  5.45 painting becomes an old photo print, flips -> him on the back, push in, colour returns   "Aur saare replicating cells..."
  7.47 hard cut on "lag": cell animation (cancer / bone marrow / hair follicle hit as he names them)
 10.80 animation pulls back into a phone, phone spins -> him on screen, push in
 11.40 WW2 gas film behind him (person cut-out)   "...world war 2 ... war gas se hui thi"
 15.80 film background dissolves back to his room; 16.30 hand-off to the kit (full view, zoom 1.2)
Usage (from work/):  python fx.py sheet   |   python fx.py render [workers]"""
import os, sys, json, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
END = 16.30
B = "../broll/"
FONT = "../../../kit/assets/Satoshi-Black.otf"
ACC = (52, 40, 232)                       # BGR of the reel accent (232, 40, 52)
cv2.setNumThreads(1)


def ease(x):
    x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)


def ease_io(x):
    x = min(max(x, 0.0), 1.0); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3


def lerp(a, b, q):
    return a + (b - a) * q


# ------------------------------------------------------------------ sources (sequential readers, seek on jumps)
class Reader:
    def __init__(self, path, w, h, fps=30):
        self.path, self.w, self.h, self.fps = path, w, h, fps
        self.p, self.pos, self.last = None, -10, None

    def get(self, t):
        k = max(0, int(round(t * self.fps)))
        if self.p is None or k < self.pos or k > self.pos + 45:
            if self.p: self.p.kill()
            self.p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{k / self.fps:.4f}", "-i", self.path,
                                       "-vf", f"fps={self.fps},scale={self.w}:{self.h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.pos = k - 1
        while self.pos < k:
            raw = self.p.stdout.read(self.w * self.h * 3)
            if len(raw) < self.w * self.h * 3:
                break
            self.last = np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3); self.pos += 1
        return self.last


IV = Reader(B + "iv_drip.mp4", 1920, 1080)
FACE = Reader("cut.mp4", W, H)
GAS = Reader(B + "gas_attack_1942.mp4", 640, 480)
PAINT = cv2.cvtColor(np.array(Image.open(B + "painting.webp").convert("RGB")), cv2.COLOR_RGB2BGR)
DYER = cv2.imread(B + "dyer3k.jpg")
DYER_FACE = (1857.0, 757.0, 540.0)        # eye-line centre x, y and face width in dyer3k.jpg (aligned to the nurse's eyes)


def view(img, cx, cy, zoom, interp=cv2.INTER_CUBIC):
    """9:16 window of img centred (cx, cy); zoom 1 = full image height (clamped inside the image)."""
    ih, iw = img.shape[:2]
    h = ih / zoom; w = h * W / H
    if w > iw: w = iw; h = w * H / W
    cx = min(max(cx, w / 2), iw - w / 2); cy = min(max(cy, h / 2), ih - h / 2)
    M = np.float32([[W / w, 0, -(cx - w / 2) * W / w], [0, H / h, -(cy - h / 2) * H / h]])
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT), (cx, cy, w, h)


def zoom12(img, interp=cv2.INTER_LINEAR):
    """= the kit's held zoom 1.2 about (540, 960), so the hand-off to the kit is pixel-identical."""
    z = 1.2
    M = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ old film look (deterministic per film frame)
yy, xx = np.mgrid[0:H, 0:W]
VIG = (1 - 0.5 * np.clip(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.6)) ** 2, 0, 1) ** 1.5)[..., None].astype(np.float32)


def old_film(img, t, amt=1.0, weave=True):
    if amt <= 0.001:
        return img
    r = np.random.default_rng(int(np.floor(t * 18)) + 11)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.clip((g - 128) * 1.10 + 132, 0, 255)
    sep = np.stack([g * 0.76, g * 0.91, g * 1.05], -1) * (1 + r.uniform(-0.045, 0.045)) * VIG
    sep += cv2.resize(r.normal(0, 13, (H // 2, W // 2)).astype(np.float32), (W, H))[..., None]
    for _ in range(int(r.integers(1, 5))):
        cv2.circle(sep, (int(r.uniform(0, W)), int(r.uniform(0, H))), int(r.uniform(1, 4)), (24, 26, 28), -1, cv2.LINE_AA)
    if r.uniform() < 0.3:
        sx = int(r.uniform(90, W - 90))
        cv2.line(sep, (sx, 0), (sx + int(r.uniform(-25, 25)), H), (190, 205, 215), 1, cv2.LINE_AA)
    if weave:
        sep = cv2.warpAffine(sep, np.float32([[1, 0, r.uniform(-2.5, 2.5)], [0, 1, r.uniform(-2.5, 2.5)]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    out = img.astype(np.float32) * (1 - amt) + sep * amt
    return np.clip(out, 0, 255).astype(np.uint8)


def step(t):                       # 18 fps projector stutter for the film shots
    return np.floor(t * 18) / 18


# ------------------------------------------------------------------ 1. IV drip -> nurse freeze -> Dyer
T_WHIP0, T_WHIP1, T_MORPH0, T_MORPH1, T_DYER1 = 0.62, 0.90, 1.55, 2.05, 2.95
NURSE_T = 0.60                     # freeze frame of the clip
NURSE = (287.0, 120.0, 340.0)      # nurse eye-line centre x, y and face width in the 1920x1080 clip at 0.60 s


def iv_cam(t):
    """(cx, cy, zoom, src_time) of the clip camera."""
    if t < T_WHIP0:
        q = t / T_WHIP0
        return lerp(1060, 1010, q), 440, lerp(1.0, 1.12, ease(q)), t
    if t < T_WHIP1:
        q = ease_io((t - T_WHIP0) / (T_WHIP1 - T_WHIP0))
        return lerp(1010, NURSE[0], q), lerp(440, NURSE[1], q), lerp(1.12, 1.35, q), NURSE_T
    q = ease((t - T_WHIP1) / (T_MORPH1 - T_WHIP1))
    return NURSE[0], NURSE[1], lerp(1.35, 1.55, q), NURSE_T


def iv_shot(t):
    cx, cy, z, st = iv_cam(t)
    img, (vx, vy, vw, vh) = view(IV.get(step(st)), cx, cy, z)
    if T_WHIP0 < t < T_WHIP1:                                   # horizontal motion blur from the whip speed
        dt = 1 / FPS
        sp = abs(iv_cam(t + dt / 2)[0] - iv_cam(t - dt / 2)[0]) * W / vw
        k = int(min(220, sp * 0.9))
        if k > 2:
            ker = np.zeros((1, k), np.float32); ker[:] = 1 / k
            img = cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REFLECT)
    return img, (vx, vy, vw, vh)


def nurse_face_out(t):
    """Where the nurse's face is on screen (x, y, width) at time t."""
    _, (vx, vy, vw, vh) = view(np.zeros((1080, 1920, 1), np.uint8), *iv_cam(t)[:3])
    s = W / vw
    return (NURSE[0] - (vx - vw / 2)) * s, (NURSE[1] - (vy - vh / 2)) * s, NURSE[2] * s


def dyer_at(fx, fy, fw):
    s = fw / DYER_FACE[2]
    M = np.float32([[s, 0, fx - DYER_FACE[0] * s], [0, s, fy - DYER_FACE[1] * s]])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(DYER, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)


def dyer_shot(t):
    a = nurse_face_out(T_MORPH1)
    if t <= T_MORPH1:
        return dyer_at(*nurse_face_out(t))
    q = ease_io((t - T_MORPH1) / (T_DYER1 + 0.5 - T_MORPH1))      # slow pull out to waist-up (keeps moving under the wipe)
    s_end = 0.55
    fw = a[2] * (s_end * DYER_FACE[2] / a[2]) ** q                 # log-linear zoom
    return dyer_at(lerp(a[0], 540, q), lerp(a[1], 430, q), fw)


def morph(t):
    q = ease((t - T_MORPH0) / (T_MORPH1 - T_MORPH0))
    fx, fy, fw = nurse_face_out(t)
    n, _ = iv_shot(t); d = dyer_shot(t)
    dist = np.sqrt((xx - fx) ** 2 + ((yy - fy) * 0.8) ** 2).astype(np.float32)
    r = lerp(-300, 2300, q)
    a = np.clip((r - dist) / 420, 0, 1)[..., None]
    return (n * (1 - a) + d * a).astype(np.uint8)


# ------------------------------------------------------------------ 2. painting
T_WIPE1, T_PAN1 = 3.45, 5.05
SMOKE = (1335.0, 560.0)
FALLEN = (560.0, 790.0)


def paint_cam(t):
    a = ease_out((t - T_DYER1) / 1.0)                               # pull out of the cannon smoke
    b = ease_io((t - 3.75) / (T_PAN1 - 3.75))                        # pan to the fallen man ("kisko" 4.88)
    z = lerp(2.3, 1.02, a) + 0.22 * b + 0.04 * max(0.0, t - T_PAN1)
    return lerp(SMOKE[0], FALLEN[0], b), lerp(SMOKE[1], FALLEN[1], b), z


def paint_shot(t):
    return view(PAINT, *paint_cam(step(t)))[0]


PL = cv2.GaussianBlur(cv2.cvtColor(PAINT, cv2.COLOR_BGR2GRAY), (0, 0), 6)


def smoke_wipe(t):
    q = ease((t - T_DYER1) / (T_WIPE1 - T_DYER1))
    lum = view(PL, *paint_cam(step(t)))[0].astype(np.float32) / 255
    lum = (lum - lum.min()) / max(1e-3, lum.max() - lum.min())
    thr = lerp(1.08, -0.25, q)
    a = np.clip((lum - thr) / 0.22, 0, 1)[..., None]
    return (dyer_shot(t) * (1 - a) + paint_shot(t) * a).astype(np.uint8)


# ------------------------------------------------------------------ 3D card (photo print / phone)
F_D0 = 1.0


def proj(p, th, tilt, D):
    F = W * F_D0 / 1.0
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    c, s = np.cos(th), np.sin(th); x, z = x * c + z * s, -x * s + z * c
    c, s = np.cos(tilt), np.sin(tilt); y, z = y * c - z * s, y * s + z * c
    d = D - z
    return np.stack([W / 2 + F * x / d, H / 2 - F * y / d], 1).astype(np.float32)


def rrect(w, h, rad, n=8):
    pts = []
    for cx, cy, a0 in ((w / 2 - rad, h / 2 - rad, 0), (-w / 2 + rad, h / 2 - rad, 90), (-w / 2 + rad, -h / 2 + rad, 180), (w / 2 - rad, -h / 2 + rad, 270)):
        for i in range(n + 1):
            a = np.radians(a0 + 90 * i / n); pts.append((cx + rad * np.cos(a), cy + rad * np.sin(a)))
    return np.array(pts)


SW, SH = 1.0, 16 / 9


def warp_into(dst, tex, corners, poly):
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(src, corners)
    wp = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    a = (m.astype(np.float32) / 255)[..., None]
    dst[:] = (dst * (1 - a) + wp * a).astype(np.uint8)


def fill(dst, poly, col):
    cv2.fillPoly(dst, [np.round(poly * 16).astype(np.int32)], col, cv2.LINE_AA, shift=4)


def card(th, tilt, D, front, back, kind, bg):
    """kind 'photo': cream paper border, thin; kind 'phone': graphite body, camera bump on the back."""
    img = bg.copy()
    if kind == "photo":
        BZ, TH, RAD, body, edge = 0.075, 0.012, 0.02, (196, 222, 236), (150, 170, 182)
    else:
        BZ, TH, RAD, body, edge = 0.045, 0.07, 0.13, (62, 60, 58), (150, 146, 140)
    PW, PH = SW + 2 * BZ, SH + 2 * BZ
    outline = rrect(PW, PH, RAD)
    pf = proj(np.c_[outline, np.full(len(outline), TH / 2)], th, tilt, D)
    pb = proj(np.c_[outline, np.full(len(outline), -TH / 2)], th, tilt, D)
    hull = cv2.convexHull(np.r_[pf, pb]).astype(np.int32)
    sh = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(sh, hull + np.int32([0, 40]), 140)
    sh = cv2.GaussianBlur(sh, (0, 0), 50).astype(np.float32) / 255
    img = (img * (1 - 0.55 * sh[..., None])).astype(np.uint8)
    cv2.fillConvexPoly(img, hull, edge, cv2.LINE_AA)
    nz = np.cos(th) * np.cos(tilt); lit = 0.6 + 0.4 * abs(nz)
    side = TH / 2 + 1e-3 if nz > 0 else -TH / 2 - 1e-3
    fill(img, pf if nz > 0 else pb, tuple(int(c * lit) for c in body) if kind == "photo" else (int(22 * lit),) * 3)
    if nz > 0:
        tex, xs = front, (-SW / 2, SW / 2)
    else:
        tex, xs = back, (SW / 2, -SW / 2)                             # back side: mirrored so it reads correctly
    if tex is not None:
        sc = np.array([[xs[0], SH / 2, side], [xs[1], SH / 2, side], [xs[1], -SH / 2, side], [xs[0], -SH / 2, side]])
        sr = rrect(SW, SH, RAD * 0.6)
        poly = proj(np.c_[sr, np.full(len(sr), side)], th, tilt, D)
        warp_into(img, (tex.astype(np.float32) * (0.78 + 0.22 * lit)).astype(np.uint8), proj(sc, th, tilt, D), poly)
    elif kind == "phone":                                                # phone back: camera bump
        bump = rrect(0.36, 0.36, 0.08) + np.array([-0.27, 0.68])
        fill(img, proj(np.c_[bump, np.full(len(bump), side)], th, tilt, D), (int(40 * lit),) * 3)
        for cx, cy in ((-0.34, 0.75), (-0.20, 0.75), (-0.34, 0.61)):
            ring = np.array([[cx + 0.05 * np.cos(a), cy + 0.05 * np.sin(a), side] for a in np.linspace(0, 6.28, 24)])
            fill(img, proj(ring, th, tilt, D), (12, 12, 14))
    return img


def card_bg(t, warm):
    yb = np.clip(1.15 - 1.5 * np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H * 0.45) / H) ** 2), 0, 1)[..., None]
    col = np.array((22, 26, 32) if warm else (30, 18, 12), np.float32)
    return (yb * col).astype(np.uint8)


# ------------------------------------------------------------------ 3. photo-print flip: painting -> him
P0, P1, P2, P3 = 5.45, 5.75, 6.08, 6.42     # pull back | flip | push in
COL0, COL1 = 6.25, 6.75                      # his colour comes back


def face_full(t):
    return zoom12(FACE.get(t))


def face_sepia(t):
    amt = 1 - ease((t - COL0) / (COL1 - COL0))
    return old_film(face_full(t), t, amt, weave=False)


def photo_flip(t):
    subs = []
    for k in range(3):
        ts = t + (k - 1) / (FPS * 6)
        a, b, c = ease_io((ts - P0) / (P1 - P0)), ease_io((ts - P1) / (P2 - P1)), ease_io((ts - P2) / (P3 - P2))
        D = F_D0 + 0.012 / 2 + 1e-3 + 1.05 * a - 1.05 * c        # card surface sits TH/2 in front: exact full frame at both ends
        th = np.radians(14 * a + 166 * b)
        tilt = np.radians(-6 * np.sin(np.pi * min(1, max(0, (ts - P0) / (P2 - P0)))))
        bg = old_film(card_bg(ts, True), ts, 0.35, weave=False)
        front = old_film(paint_shot(ts), ts) if th < np.pi / 2 else None
        back = face_sepia(ts) if th >= np.pi / 2 else None
        subs.append(card(th, tilt, D, front, back, "photo", bg).astype(np.float32))
    return (sum(subs) / len(subs)).astype(np.uint8)


# ------------------------------------------------------------------ 4. cell animation 7.47 -> 10.80 (+ inside the phone to 11.5)
T_CELL0 = 7.47
GROUPS = {   # colour BGR, hit time (word "cancer" 8.50, "marrow" 9.46, "hair" 10.52), label, label anchor
    "cancer": ((70, 72, 196), 8.42, "CANCER CELL"),
    "marrow": ((196, 150, 104), 9.38, "BONE MARROW"),
    "hair": ((96, 146, 192), 10.44, "HAIR FOLLICLE"),
}
rng = np.random.default_rng(7)
CELLS = []
CENTRES = {"cancer": (330, 560), "marrow": (760, 980), "hair": (380, 1420)}
for k, (gx, gy) in CENTRES.items():
    for i in range(11):
        a, rr = rng.uniform(0, 6.28), rng.uniform(0, 250)
        CELLS.append(dict(k=k, x=gx + rr * np.cos(a), y=gy + rr * np.sin(a) * 0.9, r=rng.uniform(52, 82),
                          ph=rng.uniform(0, 6.28), d=rng.uniform(0, 0.35), vx=rng.uniform(-8, 8), vy=rng.uniform(-8, 8)))
for i in range(9):                                                    # a few stray cells of each kind elsewhere
    k = ["cancer", "marrow", "hair"][i % 3]
    CELLS.append(dict(k=k, x=rng.uniform(120, 960), y=rng.uniform(300, 1650), r=rng.uniform(36, 52), ph=rng.uniform(0, 6.28),
                      d=rng.uniform(0, 0.35), vx=rng.uniform(-8, 8), vy=rng.uniform(-8, 8)))
CBG = card_bg(0, False)
CBG = cv2.add(CBG, np.full_like(CBG, 6))


def label(img, text, x, y, col, a):
    if a <= 0: return img
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    f = ImageFont.truetype(FONT, 52)
    tw = d.textlength(text, font=f); pad = 22
    bx0, by0 = x - tw / 2 - pad - 18, y - 38
    d.rounded_rectangle((bx0, by0, bx0 + tw + 2 * pad + 18, by0 + 76), 38, fill=(12, 14, 22, int(200 * a)))
    rgb = (col[2], col[1], col[0])
    d.ellipse((bx0 + pad - 6, y - 8, bx0 + pad + 10, y + 8), fill=rgb + (int(255 * a),))
    d.text((bx0 + pad + 22, y + 2), text, font=f, fill=(255, 255, 255, int(255 * a)), anchor="lm")
    im.alpha_composite(lay)
    return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def cells(t):
    img = CBG.copy().astype(np.float32)
    lt = t - T_CELL0
    z = 1.0 + 0.035 * lt
    ov = np.zeros((H, W, 3), np.float32)
    for c in CELLS:
        col, hit, _ = GROUPS[c["k"]]
        age = t - (hit + c["d"])
        s = 1.0 if age < 0 else max(0.0, 1 - ease(age / 0.7))
        if s <= 0.01:
            continue
        x = W / 2 + (c["x"] + c["vx"] * lt - W / 2) * z
        y = H / 2 + (c["y"] + c["vy"] * lt - H / 2) * z
        rr = c["r"] * z * (0.93 + 0.05 * np.sin(1.7 * t + c["ph"])) * (0.35 + 0.65 * s)
        cc = np.array(col, np.float32) * (0.45 + 0.55 * s)
        ax = (int(rr * 0.55), int(rr * 1.3)) if c["k"] == "hair" else (int(rr), int(rr * 0.92))
        ang = int(np.degrees(c["ph"]))
        cv2.ellipse(ov, (int(x), int(y)), ax, ang, 0, 360, (cc * 0.32).tolist(), -1, cv2.LINE_AA)
        cv2.ellipse(ov, (int(x), int(y)), ax, ang, 0, 360, cc.tolist(), 4, cv2.LINE_AA)
        cv2.circle(ov, (int(x + rr * 0.12), int(y - rr * 0.08)), max(3, int(rr * 0.3)), (cc * 0.85).tolist(), -1, cv2.LINE_AA)
        if 0 < age < 0.5:                                              # soft ring as the drug reaches it
            cv2.circle(ov, (int(x), int(y)), int(rr * (1.1 + age)), (cc * (1 - age / 0.5)).tolist(), 2, cv2.LINE_AA)
    glow = cv2.GaussianBlur(ov, (0, 0), 9)
    img = img + ov + 0.6 * glow
    r = np.random.default_rng(5)                                       # drug drops: a slow pale rain from the top (the IV drip)
    for i in range(40):
        x0 = r.uniform(60, W - 60); sp = r.uniform(560, 820); d0 = r.uniform(0, 2.6)
        if lt < d0:
            continue
        y = ((lt - d0) * sp) % (H + 300) - 120
        for k in range(4):                                             # streak: bright head, fading tail
            c = 240 - 45 * k
            cv2.line(img, (int(x0), int(y - k * 16)), (int(x0), int(y - (k + 1) * 16)), (c, c + 4, c + 8), max(1, 5 - k), cv2.LINE_AA)
        cv2.circle(img, (int(x0), int(y)), 5, (238, 244, 248), -1, cv2.LINE_AA)
    out = np.clip(img, 0, 255).astype(np.uint8)
    for kname, (col, hit, txt) in GROUPS.items():                      # labels pop as he names each kind
        a = ease((t - (hit - 0.09)) / 0.22)
        gx, gy = CENTRES[kname]
        out = label(out, txt, int(W / 2 + (gx - W / 2) * z) + (120 if kname != "marrow" else -60), int(H / 2 + (gy - 290 - H / 2) * z), col, a)
    return out


# ------------------------------------------------------------------ 5. him with the WW2 film behind (person cut-out)
GAS_SHOTS = [(11.31, 166.0), (13.06, 328.0), (14.20, 267.2)]       # reel start (0.09 s before the word), film time
WW0, WW1 = 15.75, 16.08                                             # dissolve back to his room
_seg = None
_prev_mask = {"k": None, "a": None}


def segmenter():
    global _seg
    if _seg is None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        _seg = (mp, vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path="../../../kit/assets/selfie_multiclass.tflite"),
            running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True)))
    return _seg


def person_mask(t, raw):
    mp, seg = segmenter()
    w, h = W // 2, H // 2
    small = cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    m = [np.squeeze(x.numpy_view()) for x in res.confidence_masks]
    a = 1.0 - cv2.resize(m[0], (w, h), interpolation=cv2.INTER_LINEAR)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    a = np.clip((cv2.ximgproc.guidedFilter(g, a.astype(np.float32), 8, 1e-4) - 0.2) / 0.55, 0, 1)
    k = int(round(t * FPS))
    if _prev_mask["k"] == k - 1 and abs(t - 11.45) > 0.02:             # temporal smoothing in sequential render, not across the cut
        a = 0.6 * a + 0.4 * _prev_mask["a"]
    _prev_mask.update(k=k, a=a)
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)


def gas_bg(t):
    st, ft = next((s, f) for s, f in reversed(GAS_SHOTS) if t >= s or s == GAS_SHOTS[0][0])
    fr = GAS.get(ft + step(max(0.0, t - st)))
    fr = fr[16:464, 16:624]                                             # trim the film's dark frame edge
    img, _ = view(fr, fr.shape[1] / 2, fr.shape[0] / 2, 1.0)
    img = cv2.GaussianBlur(img, (0, 0), 1.6)
    return old_film(img, t, 1.0)


def zoom_about(img, z, interp=cv2.INTER_LINEAR):
    M = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)


def ww2_zoom(t):
    """1.2 (kit) -> 1.0 while the war film plays, so more of it shows around him -> 1.2 again before the hand-off."""
    return 1.2 - 0.2 * ease((t - 12.05) / 0.45) + 0.2 * ease((t - 15.72) / 0.50)


def face_ww2(t):
    raw = FACE.get(t); z = ww2_zoom(t)
    a = zoom_about(person_mask(t, raw), z)[..., None]
    f = zoom_about(raw, z).astype(np.float32)
    bg = gas_bg(t).astype(np.float32)
    q = ease((t - WW0) / (WW1 - WW0))
    if q > 0:
        bg = bg * (1 - q) + f * q
    return np.clip(f * a + bg * (1 - a), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 6. phone flip: cells -> him (with the WW2 film behind)
A0, A1, B1, C1 = 10.80, 11.10, 11.55, 12.05


def phone_flip(t):
    subs = []
    for k in range(3):
        ts = t + (k - 1) / (FPS * 6)
        a, b, c = ease_io((ts - A0) / (A1 - A0)), ease_io((ts - A1) / (B1 - A1)), ease_io((ts - B1) / (C1 - B1))
        D = F_D0 + 0.07 / 2 + 1e-3 + 0.95 * a - 0.95 * c         # screen sits TH/2 in front: exact full frame at both ends
        th = np.radians(18 * a + 342 * b)
        tilt = np.radians(-7 * np.sin(np.pi * min(1, max(0, (ts - A0) / (B1 - A0)))))
        tex = cells(ts) if th < np.pi else face_ww2(ts)
        front = tex if np.cos(th) > 0 else None
        subs.append(card(th, tilt, D, front, None, "phone", cv2.add(card_bg(ts, False), np.full((H, W, 3), 8, np.uint8))).astype(np.float32))
    return (sum(subs) / len(subs)).astype(np.uint8)


# ------------------------------------------------------------------ timeline
def frame(t):
    if t < T_MORPH0:
        img = iv_shot(t)[0]
    elif t < T_MORPH1:
        img = morph(t)
    elif t < T_DYER1:
        img = dyer_shot(t)
    elif t < T_WIPE1:
        img = smoke_wipe(t)
    elif t < P0:
        img = paint_shot(t)
    else:
        img = None
    if img is not None:
        return old_film(img, t)
    if t < P3:
        return photo_flip(t)
    if t < T_CELL0:
        return face_sepia(t)
    if t < A0:
        return cells(t)
    if t < C1:
        return phone_flip(t)
    return face_ww2(t)


CAPS = [(0.08, 0.70, "CHEMOTHERAPY"), (0.74, 2.90, "= *GENERAL DYER*"), (2.94, 5.60, "DOESN'T SEE *WHO* IT KILLS"),
        (5.78, 7.47, "KILLS ALL *DIVIDING* CELLS"), (12.46, 15.80, "BORN FROM *WAR GAS*")]


def draw_caption(img, t, y=870, size=64):
    txt = next((c for a, b, c in CAPS if a - 0.09 <= t < b), None)
    if not txt: return img
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, size); parts = txt.split("*"); ws = [d.textlength(p, font=f) for p in parts]
    x = (W - sum(ws)) / 2
    for i, (p, w) in enumerate(zip(parts, ws)):
        for o in (4, 3): d.text((x + o, y + o), p, font=f, fill=(0, 0, 0), anchor="lm")
        d.text((x, y), p, font=f, fill=(232, 40, 52) if i % 2 else (255, 255, 255), anchor="lm"); x += w
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def sheet():
    ts = [0.10, 0.45, 0.70, 0.80, 0.95, 1.30, 1.62, 1.75, 1.88, 2.10, 2.60, 3.02, 3.15, 3.30, 3.70, 4.40, 5.00, 5.40,
          5.55, 5.70, 5.85, 5.95, 6.10, 6.30, 6.60, 7.20, 7.60, 8.10, 8.80, 9.70, 10.70, 10.95, 11.20, 11.40, 11.60,
          11.85, 12.20, 13.40, 14.60, 15.50, 15.95, 16.25]
    tiles = []
    for t in ts:
        im = cv2.resize(draw_caption(frame(t), t), (270, 480), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"{t:.2f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(im, f"{t:.2f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(im); print(f"{t:.2f}", flush=True)
    while len(tiles) % 7: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)]
    cv2.imwrite("fx_sheet_a.jpg", np.vstack(rows[:3]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite("fx_sheet_b.jpg", np.vstack(rows[3:]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    # alignment check: nurse face box on the freeze frame, Dyer face at the same spot
    t = 1.80
    dbg = np.hstack([iv_shot(t)[0], dyer_shot(t)])
    fx, fy, fw = nurse_face_out(t)
    for o in (0, W):
        cv2.rectangle(dbg, (int(o + fx - fw / 2), int(fy - fw / 2)), (int(o + fx + fw / 2), int(fy + fw / 2)), (0, 255, 0), 3)
    cv2.imwrite("fx_align.jpg", cv2.resize(dbg, (1080, 960)), [cv2.IMWRITE_JPEG_QUALITY, 88])


def render_range(n0, n1):
    os.makedirs("anim/fx", exist_ok=True)
    for n in range(n0, n1):
        cv2.imwrite(f"anim/fx/{n:05d}.jpg", frame(n / FPS), [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if mode == "sheet":
        sheet()
    elif mode == "chunk":
        render_range(int(sys.argv[2]), int(sys.argv[3]))
    else:
        N = int(round(END * FPS)); nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        cuts = [0, 46, 120, 225, 324, 352, N]                    # chunk borders at shot changes (keeps readers sequential)
        cuts = sorted(set(cuts))
        jobs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        procs, q = [], list(jobs)
        while q or procs:
            while q and len(procs) < nw:
                a, b = q.pop(0); procs.append(subprocess.Popen([sys.executable, "fx.py", "chunk", str(a), str(b)]))
            procs[0].wait(); procs.pop(0)
        print("anim/fx", N, "frames")
