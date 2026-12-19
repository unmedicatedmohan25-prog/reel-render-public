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
END = 35.06                                  # = sum of the reel.json pieces (kit total_dur)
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


# ------------------------------------------------------------------ 1. IV drip -> speed ramp to the patient -> Dyer's face on hers
# clip: bags 0-1.3 s, camera tilts down past the nurse, patient's face 8-10.27 s. Speed ramp through it, land on her face.
T_RAMP0, T_RAMP1, T_LAND = 0.45, 1.25, 1.55      # 1x on the bags | fast ramp (motion blur) | slow down onto her face | freeze
CT_RAMP1, PAT_T = 9.95, 10.10                    # clip time at the end of the ramp | frozen clip frame
T_FACE0, T_FACE1 = 1.50, 1.90                    # his face takes over hers: he IS the patient through "General Dyer ki tarah"
T_MORPH0, T_MORPH1, T_DYER1 = 2.35, 2.85, 3.05   # face turns upright while the hospital dissolves into his photo | smoke wipe starts
PAT_PTS = np.float32([[1322, 378], [1450, 520], [1110, 570]])       # patient at 10.10 s: far eye, near eye, mouth (1920x1080 clip)
DY_PTS = np.float32([[1747, 760], [1953, 760], [1853, 1027]])        # his screen-left eye, screen-right eye, mouth (dyer3k.jpg)
DY_MID = DY_PTS[:2].mean(0)
DY_EYE = float(np.linalg.norm(DY_PTS[1] - DY_PTS[0]))
def _fit_on_patient(rot_deg=52.0, scale=0.98):
    """Rigid fit (rotate + scale, no shear) of his face onto hers: her eyes/mouth are foreshortened (head tilted back),
    so a 3-point affine would squash him. Returns where his three points land in the clip."""
    her_eye_mid = PAT_PTS[:2].mean(0); her_anchor = (her_eye_mid + PAT_PTS[2]) / 2
    his_anchor = (DY_MID + DY_PTS[2]) / 2
    a = np.radians(rot_deg); R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * scale
    return ((DY_PTS - his_anchor) @ R.T + her_anchor).astype(np.float32)


PAT_FIT = _fit_on_patient()
DMASK = np.zeros(DYER.shape[:2], np.float32)                         # his face: cap brim to chin, ear to ear
cv2.ellipse(DMASK, (1850, 880), (215, 335), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
DMASK = cv2.GaussianBlur(DMASK, (0, 0), 30)


def clip_time(t):
    if t < T_RAMP0:
        return t
    if t < T_RAMP1:                                                  # speed 1x at both ends, ~20x in the middle
        q = (t - T_RAMP0) / (T_RAMP1 - T_RAMP0)
        return t + (CT_RAMP1 - T_RAMP1) * ease_io(q)
    if t < T_LAND:                                                   # 1x easing to a stop on her face
        u = (t - T_RAMP1) / (T_LAND - T_RAMP1)
        return CT_RAMP1 + (T_LAND - T_RAMP1) * (u - u * u / 2)
    return PAT_T


T_ROLL0, T_ROLL1, ROLL = 1.30, 2.05, -52.0        # camera rolls her tilted head upright while his face takes over hers


def iv_cam(t):
    """(cx, cy, zoom, roll_deg) of the 9:16 window on the 1920x1080 clip."""
    q = ease_io((t - T_RAMP0) / (T_RAMP1 - T_RAMP0))
    p = ease_io((t - T_RAMP1) / (T_ROLL1 - T_RAMP1))
    cx = lerp(lerp(1060, 1030, min(1, t / T_RAMP0)), 1385, q)
    z = 1.0 + 0.04 * min(1, t / T_RAMP0) * (1 - q) + 0.10 * p
    return lerp(cx, 1250, p), 540.0, z, ROLL * ease_io((t - T_ROLL0) / (T_ROLL1 - T_ROLL0))


def view_M(t):
    cx, cy, z, deg = iv_cam(t)
    a = np.radians(deg); ca, sa = np.cos(a), abs(np.sin(a))
    z = max(z, (0.5622 * sa + ca) * 1.01)                              # never show past the clip's edge while rolling
    vh = 1080 / z; vw = vh * W / H
    bw, bh = vw * ca + vh * sa, vw * sa + vh * ca                      # rotated window's bounding box in the clip
    cx = min(max(cx, bw / 2), 1920 - bw / 2); cy = min(max(cy, bh / 2), 1080 - bh / 2)
    s = H / vh
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    return np.c_[R, np.float32([W / 2, H / 2]) - R @ np.float32([cx, cy])].astype(np.float32)


def iv_shot(t):
    ts = step(t)
    c0, c1 = clip_time(max(0.0, ts - 1 / 36)), clip_time(ts + 1 / 36)
    n = int(min(10, max(1, round((c1 - c0) * 30))))                  # motion blur = blend of the clip frames this film frame covers
    acc = None
    for k in range(n):
        f = IV.get(c0 + (c1 - c0) * (k + 0.5) / n if n > 1 else clip_time(ts)).astype(np.float32)
        acc = f if acc is None else acc + f
    src = (acc / n).astype(np.uint8)
    return cv2.warpAffine(src, view_M(ts), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def pts_on_patient(t):
    M = view_M(step(t))
    return (np.c_[PAT_FIT, np.ones(3)] @ M.T).astype(np.float32)


def pts_upright(fx, fy, fw):
    return ((DY_PTS - DY_MID) * fw / DY_EYE + np.float32([fx, fy])).astype(np.float32)


EYE_UP = None


def dyer_pts(t):
    """Screen positions of his eyes + mouth: on her face -> turning upright -> slow pull out to waist-up."""
    p0 = pts_on_patient(min(t, T_MORPH1))
    pe = pts_on_patient(T_MORPH1)
    fw0 = float(np.linalg.norm(pe[1] - pe[0]))
    mx, my = pe[:2].mean(0)
    up = pts_upright(mx, my, fw0)
    if t <= T_MORPH0:
        return p0
    if t <= T_MORPH1:
        q = ease_io((t - T_MORPH0) / (T_MORPH1 - T_MORPH0))
        return (p0 * (1 - q) + up * q).astype(np.float32)
    q = ease_io((t - T_MORPH1) / (T_DYER1 + 0.5 - T_MORPH1))
    fw = fw0 * ((0.42 * W / 2.6) / fw0) ** q                         # log-linear zoom out
    return pts_upright(lerp(mx, 540, q), lerp(my, 520, q), fw)


def dyer_warp(t, img=None):
    A = cv2.getAffineTransform(DY_PTS, dyer_pts(t))
    s = np.sqrt(abs(np.linalg.det(A[:, :2])))
    return cv2.warpAffine(DYER if img is None else img, A, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


def dyer_shot(t):
    return dyer_warp(t)


def face_on_patient(t):
    """His face cloned into hers (Poisson blend takes her skin tone and light at the edges): he is the patient for a moment."""
    base = iv_shot(t)
    a = ease((t - T_FACE0) / (T_FACE1 - T_FACE0))
    if a <= 0:
        return base
    face = dyer_warp(t).astype(np.float32)
    m = dyer_warp(t, DMASK)
    g_b = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32); g_f = face[..., 0]
    w = m > 0.6
    if w.sum() > 100:
        face = (face - g_f[w].mean()) * 1.1 + g_b[w].mean() * 0.95
    face = np.clip(face, 0, 255).astype(np.uint8)
    mb = ((m > 0.3) * 255).astype(np.uint8)
    mb[:4] = 0; mb[-4:] = 0; mb[:, :4] = 0; mb[:, -4:] = 0
    x, y, bw, bh = cv2.boundingRect(mb)
    out = base
    if bw > 20 and bh > 20:
        try:
            out = cv2.seamlessClone(face, base, mb, (x + bw // 2, y + bh // 2), cv2.NORMAL_CLONE)
        except cv2.error:
            out = base
    al = (np.clip(m * 1.4, 0, 1) * a)[..., None]
    return np.clip(base * (1 - al) + out.astype(np.float32) * al, 0, 255).astype(np.uint8)


def morph(t):
    q = ease((t - T_MORPH0) / (T_MORPH1 - T_MORPH0))
    n = face_on_patient(t); d = dyer_shot(t)
    fx, fy = dyer_pts(t)[:2].mean(0)
    dist = np.sqrt((xx - fx) ** 2 + ((yy - fy) * 0.8) ** 2).astype(np.float32)
    r = lerp(150, 2300, q)
    a = np.clip((r - dist) / 420, 0, 1)[..., None]
    a = np.maximum(a, dyer_warp(t, DMASK)[..., None])                # his face stays put
    return (n * (1 - a) + d * a).astype(np.uint8)


def open_zoom(t):                                                   # = the kit's opening zoom: 1.0 -> 1.2 over 3 s, then held
    return 1.0 + 0.2 * ease(min(1.0, t / 3.0))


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
P0, P1 = 5.62, 6.00                          # he appears in front of the painting (cut-out, like the WW2 shot), before "Aur saare" 5.78
BG0, BG1 = 6.10, 6.95                        # the painting behind him dissolves into his room
COL0, COL1 = 5.95, 7.45                      # old film -> today, gradually (sepia, grain, vignette fade together)


def face_full(t):
    return zoom12(FACE.get(t))


def face_sepia(t):
    """Him cut out in front of the painting -> painting dissolves into his room -> old film fades to today's colour."""
    amt = 1 - ease((t - COL0) / (COL1 - COL0))
    a = ease_out((t - P0) / (P1 - P0))                                 # appear: fade + settle from 1.07 (no slide)
    q = ease_io((t - BG0) / (BG1 - BG0))
    room = face_full(t)
    if a >= 1 and q >= 1:
        return old_film(room, t, amt, weave=False)
    raw = FACE.get(t)
    m = zoom12(person_mask(t, raw))
    sc = lerp(1.07, 1.0, a)
    if sc > 1.0005:                                                    # settle about his chest
        M = np.float32([[sc, 0, (1 - sc) * W / 2], [0, sc, (1 - sc) * H * 0.62]])
        fg = cv2.warpAffine(room, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
    else:
        fg = room
    bg = zoom_about(paint_shot(t), 1.2).astype(np.float32)
    if q > 0:
        bg = bg * (1 - q) + room.astype(np.float32) * q
    al = (m * a)[..., None]
    out = np.clip(fg.astype(np.float32) * al + bg * (1 - al), 0, 255).astype(np.uint8)
    return old_film(out, t, max(amt, 1.0 if t < COL0 else amt), weave=t < P1)


def photo_flip(t):
    subs = []
    for k in range(3):
        ts = t + (k - 1) / (FPS * 6)
        a, b, c = ease_io((ts - P0) / (P1 - P0)), ease_io((ts - P1) / (P2 - P1)), ease_io((ts - P2) / (P3 - P2))
        D = F_D0 + 0.012 / 2 + 1e-3 + 1.05 * a - 1.05 * c        # card surface sits TH/2 in front: exact full frame at both ends
        th = np.radians(14 * a + 166 * b)
        tilt = np.radians(-6 * np.sin(np.pi * min(1, max(0, (ts - P0) / (P2 - P0)))))
        bg = old_film(card_bg(ts, True), ts, 0.35, weave=False)
        front = old_film(zoom_about(paint_shot(ts), 1.2), ts) if th < np.pi / 2 else None
        back = face_sepia(ts) if th >= np.pi / 2 else None
        subs.append(card(th, tilt, D, front, back, "photo", bg).astype(np.float32))
    return (sum(subs) / len(subs)).astype(np.uint8)


# ------------------------------------------------------------------ 4. cell animation 7.47 -> 10.80 (+ inside the phone to 11.5)
T_CELL0 = 7.85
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


JK_IN0, JK_IN1 = 6.85, 7.85        # push into the embroidery on his jacket -> the cells (red flower = red cancer cells)
JK_OUT0, JK_OUTX, JK_OUT1 = 10.70, 11.05, 11.95   # cells push in -> his jacket embroidery -> pull back out to him
JZ = 7.0                            # how far into the embroidery
CANCER_F = (330.0, 560.0)


def cell_cam(t):
    """screen = (p - F) * Z + S: starts zoomed into the red cancer cluster (matching the red flower), ends zoomed into the centre."""
    if t < JK_OUT0:
        q = ease_out((t - T_CELL0) / 0.65)
        Z = 3.2 ** (1 - q)
        S = (lerp(W / 2, CANCER_F[0], q), lerp(H / 2, CANCER_F[1], q))
        return Z, CANCER_F, S
    q = min(1.0, max(0.0, (t - JK_OUT0) / (JK_OUTX + 0.06 - JK_OUT0))) ** 2
    return 3.2 ** q, (W / 2, H / 2), (W / 2, H / 2)


def cells(t):
    img = CBG.copy().astype(np.float32)
    lt = max(0.0, t - T_CELL0)
    z = 1.0 + 0.035 * lt
    Zc, F, S = cell_cam(t)
    tf = lambda x, y: ((x - F[0]) * Zc + S[0], (y - F[1]) * Zc + S[1])
    ov = np.zeros((H, W, 3), np.float32)
    for c in CELLS:
        col, hit, _ = GROUPS[c["k"]]
        age = t - (hit + c["d"])
        s = 1.0 if age < 0 else max(0.0, 1 - ease(age / 0.7))
        if s <= 0.01:
            continue
        x = W / 2 + (c["x"] + c["vx"] * lt - W / 2) * z
        y = H / 2 + (c["y"] + c["vy"] * lt - H / 2) * z
        x, y = tf(x, y)
        rr = c["r"] * z * Zc * (0.93 + 0.05 * np.sin(1.7 * t + c["ph"])) * (0.35 + 0.65 * s)
        cc = np.array(col, np.float32) * (0.45 + 0.55 * s)
        ax = (int(rr * 0.55), int(rr * 1.3)) if c["k"] == "hair" else (int(rr), int(rr * 0.92))
        ang = int(np.degrees(c["ph"]))
        cv2.ellipse(ov, (int(x), int(y)), ax, ang, 0, 360, (cc * 0.32).tolist(), -1, cv2.LINE_AA)
        cv2.ellipse(ov, (int(x), int(y)), ax, ang, 0, 360, cc.tolist(), max(2, int(4 * Zc)), cv2.LINE_AA)
        cv2.circle(ov, (int(x + rr * 0.12), int(y - rr * 0.08)), max(3, int(rr * 0.3)), (cc * 0.85).tolist(), -1, cv2.LINE_AA)
        if 0 < age < 0.5:                                              # soft ring as the drug reaches it
            cv2.circle(ov, (int(x), int(y)), int(rr * (1.1 + age)), (cc * (1 - age / 0.5)).tolist(), 2, cv2.LINE_AA)
    glow = cv2.GaussianBlur(ov, (0, 0), 9 * Zc)
    img = img + ov + 0.6 * glow
    r = np.random.default_rng(5)                                       # drug drops: a slow pale rain from the top (the IV drip)
    for i in range(40):
        x0 = r.uniform(60, W - 60); sp = r.uniform(560, 820); d0 = r.uniform(0, 2.6)
        if lt < d0:
            continue
        y = ((lt - d0) * sp) % (H + 300) - 120
        for k in range(4):                                             # streak: bright head, fading tail
            c = 240 - 45 * k
            pa, pb = tf(x0, y - k * 16), tf(x0, y - (k + 1) * 16)
            cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (c, c + 4, c + 8), max(1, int((5 - k) * Zc)), cv2.LINE_AA)
        ph = tf(x0, y)
        cv2.circle(img, (int(ph[0]), int(ph[1])), int(5 * Zc), (238, 244, 248), -1, cv2.LINE_AA)
    out = np.clip(img, 0, 255).astype(np.uint8)
    for kname, (col, hit, txt) in GROUPS.items():                      # labels pop as he names each kind
        a = ease((t - (hit - 0.09)) / 0.22)
        gx, gy = CENTRES[kname]
        lx, ly = tf(W / 2 + (gx - W / 2) * z + (120 if kname != "marrow" else -60), H / 2 + (gy - 290 - H / 2) * z)
        out = label(out, txt, int(lx), int(ly), col, a * (1 - ease((t - 10.85) / 0.2)))
    return out


# ------------------------------------------------------------------ 5. him with the WW2 film behind (person cut-out)
GAS_SHOTS = [(11.31, 166.0), (13.06, 328.0), (14.20, 267.2)]       # reel start (0.09 s before the word), film time
WW0, WW1 = 15.45, 16.25                                             # dissolve back to his room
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
    if _prev_mask["k"] == k - 1 and min(abs(t - c) for c in (11.45, 18.91, 25.80)) > 0.02:             # temporal smoothing in sequential render, not across the cut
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
    return 1.2 - 0.2 * ease((t - 12.05) / 0.90) + 0.2 * ease((t - 15.30) / 0.90)


def face_ww2(t):
    raw = FACE.get(t); z = ww2_zoom(t)
    a = zoom_about(person_mask(t, raw), z)[..., None]
    f = zoom_about(raw, z).astype(np.float32)
    bg = gas_bg(t).astype(np.float32)
    q = ease((t - WW0) / (WW1 - WW0))
    if q > 0:
        bg = bg * (1 - q) + f * q
    return np.clip(f * a + bg * (1 - a), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 6. jacket embroidery portal (in to the cells, back out to him)
_tpl = {}


def jacket_point(t, img, ref_t, ref_xy):
    """Track the embroidery (parrot + red flower) on his jacket by template matching against a reference frame."""
    if ref_t not in _tpl:
        r = cv2.cvtColor(zoom12(FACE.get(ref_t)), cv2.COLOR_BGR2GRAY)
        x, y = int(ref_xy[0]), int(ref_xy[1])
        _tpl[ref_t] = r[y - 90:y + 90, x - 90:x + 90].copy()
    tpl = _tpl[ref_t]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x0, y0 = int(ref_xy[0]) - 90 - 150, int(ref_xy[1]) - 90 - 150
    x0, y0 = max(0, x0), max(0, y0)
    win = g[y0:min(H, y0 + 480), x0:min(W, x0 + 480)]
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(res)
    if best < 0.35:
        return np.float32(ref_xy)
    return np.float32([x0 + bx + 90, y0 + by + 90])


def zoom_to(img, Z, P, Sxy):
    Z = max(1.0, Z)                                                     # clamp the target so the frame never shows past its edge
    sx = min(max(Sxy[0], W - Z * (W - P[0])), Z * P[0]); sy = min(max(Sxy[1], H - Z * (H - P[1])), Z * P[1])
    M = np.float32([[Z, 0, sx - P[0] * Z], [0, Z, sy - P[1] * Z]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def zoom_blur(img, Zs, P, Ss):
    return (sum(zoom_to(img, Z, P, S).astype(np.float32) for Z, S in zip(Zs, Ss)) / len(Zs)).astype(np.uint8)


def jacket_in(t):
    base = face_sepia(t)
    P = jacket_point(t, zoom12(FACE.get(t)), 7.20, (962, 1380))
    Zs, Ss = [], []
    for k in range(3):
        q = min(1.0, max(0.0, (t + (k - 1) / 90 - JK_IN0) / (JK_IN1 - JK_IN0)))
        Zs.append(JZ ** (q ** 2.4)); e = ease(q); Ss.append((lerp(P[0], W / 2, e), lerp(P[1], H / 2, e)))
    img = zoom_blur(base, Zs, P, Ss)
    a = ease((t - (JK_IN1 - 0.08)) / 0.16)                             # the red flower dissolves into the red cancer cells
    return img if a <= 0 else (img * (1 - a) + cells(t) * a).astype(np.uint8)


def jacket_out(t):
    base = face_ww2(t)
    P = jacket_point(t, zoom12(FACE.get(t)), 11.80, (960, 1345))
    Zs, Ss = [], []
    for k in range(3):
        q = min(1.0, max(0.0, (t + (k - 1) / 90 - JK_OUTX) / (JK_OUT1 - JK_OUTX)))
        e = ease_out(q); Zs.append(JZ ** (1 - e)); Ss.append((lerp(W / 2, P[0], ease(q)), lerp(H / 2, P[1], ease(q))))
    img = zoom_blur(base, Zs, P, Ss)
    a = 1 - ease((t - (JK_OUTX - 0.04)) / 0.12)                         # cells dissolve into the embroidery
    return img if a <= 0 else (img * (1 - a) + cells(t) * a).astype(np.uint8)


# ------------------------------------------------------------------ (old) phone flip, no longer used: cells -> him (with the WW2 film behind)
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



# ------------------------------------------------------------------ 7. rest of the reel (16.3 -> end): B-roll, him cut out over B-roll, 90 % counter
def _br(f, w, h):
    return Reader(B + f, w, h)


BR = {   # name: (reader, clip start s, crop centre x in the clip[, crop centre y, zoom])
    "crowd": (_br("mk_4401.mp4", 1920, 1080), 3.0, 960),      # lakhon log
    "girl": (_br("mk_5551.mp4", 1280, 720), 13.0, 780),       # childhood leukemia -> 1950s (old film)
    "smile": (_br("mk_5550.mp4", 1280, 720), 15.0, 470, 560, 1.45),   # aaj 90 % survive (the girl, smiling)
    "ivmon": (_br("mk_46366.mp4", 1280, 720), 2.0, 330),      # side effects
    "wig": (_br("mk_48080.mp4", 1280, 720), 1.0, 300),        # hair fall (wig comes off)
    "stomach": (_br("mk_45697.mp4", 1280, 720), 4.0, 640),    # vomiting
    "sleepy": (_br("mk_51405.mp4", 1080, 1920), 9.0, 540),    # thakaan
    "bald": (_br("mk_48080.mp4", 1280, 720), 9.0, 340),       # temporary: she smiles, bald
    "gym": (_br("mk_42898_4k.mp4", 3840, 2160), 2.0, 1760),   # exercise (4K source: sharp full screen)
}
CROWD0, GIRL0, OLD0, SMILE0, SIDE0, TEMP0, FACE2, GYM0, FACE3 = 17.28, 18.82, 21.20, 23.95, 26.45, 30.02, 30.88, 31.95, 34.45
# 720p stock clips play in the kit's split view (panel on top, him below): frames anim/split/00000.jpg = reel time SPLIT_T0
SPLIT_T0, SPLIT_T1 = 18.60, 31.30                 # = reel.json split segment t0 (t - lead) ... after the roll back to full
DIVH = 1152
PANEL = {"girl": (780, 360, 1.0), "smile": (470, 470, 1.15), "ivmon": (360, 360, 1.0), "wig": (330, 340, 1.0),
         "stomach": (640, 360, 1.0), "sleepy": (540, 1000, 1.0), "bald": (340, 360, 1.0)}   # crop centre + zoom in the 1080x1152 panel
MONTAGE = [(27.80, "wig"), (28.62, "stomach"), (29.30, "sleepy")]   # full-screen, one shot per side effect


def broll(name, t, t0, dur=2.0, film=False):
    rd, ss, cx = BR[name][:3]
    cy, z0 = (BR[name][3], BR[name][4]) if len(BR[name]) > 3 else (None, 1.0)
    tt = step(t) if film else t
    img = rd.get(ss + max(0.0, tt - t0))
    return view(img, cx, img.shape[0] / 2 if cy is None else cy, z0 * (1.0 + 0.06 * ease((t - t0) / max(0.5, dur))))[0]


def face_cut(t, bg, z):
    raw = FACE.get(t)
    a = zoom_about(person_mask(t, raw), z)[..., None]
    f = zoom_about(raw, z).astype(np.float32)
    return np.clip(f * a + bg.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)


def crowd_shot(t):
    z = 1.2 - 0.12 * ease_out((t - CROWD0) / 0.4) + 0.12 * ease((t - 18.20) / 0.40)
    room = zoom_about(FACE.get(t), z).astype(np.float32)
    bg = broll("crowd", t, CROWD0, 1.6).astype(np.float32)
    q = ease((t - CROWD0) / 0.2) * (1 - ease((t - 18.20) / 0.40))     # crowd behind him, back to his room (zoom 1.2) by 18.60 for the kit
    return face_cut(t, room * (1 - q) + bg * q, z)


def girl_shot(t):
    img = broll("girl", t, GIRL0, OLD0 + 2.75 - GIRL0, film=t >= OLD0 + 0.12)
    return old_film(img, t, ease((t - OLD0) / 0.3))                    # "1950s": the same ward turns into old film


def box_caption(im, txt, y, sz=72):
    """Same look as the kit's cap_style "box": white words with a black outline, keyword white on a solid accent box."""
    from PIL import ImageFilter
    f = ImageFont.truetype(FONT, sz); d0 = ImageDraw.Draw(im)
    px, py, gap, sw = int(sz * 0.22), int(sz * 0.12), int(sz * 0.10), max(2, int(round(sz * 0.085)))
    bb = d0.textbbox((0, 0), "HG", font=f); th = bb[3] - bb[1]
    segs = [(p.strip() if i % 2 else p, i % 2 == 1) for i, p in enumerate(txt.split("*")) if p.strip()]
    ws = [d0.textlength(p, font=f) + (2 * px + 2 * gap if hh else 0) for p, hh in segs]
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    x = (im.width - sum(ws)) / 2; top = y - th / 2; yt = top - bb[1]
    for (p, hh), w in zip(segs, ws):
        if hh:
            d.rounded_rectangle((x + gap, top - py, x + w - gap, top + th + py), int(sz * 0.16), fill=(196, 58, 72, 255))
            d.text((x + gap + px, yt), p, font=f, fill=(255, 255, 255, 255))
        else:
            d.text((x, yt), p, font=f, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
        x += w
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); sh.putalpha(lay.getchannel("A").filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.75)))
    im = im.convert("RGBA"); im.alpha_composite(sh, (0, 6)); im.alpha_composite(lay)
    return im.convert("RGB")


def counter(img, t):
    """'90% SURVIVE' at the caption line: the number counts up from 0 as he says it (no kit caption here)."""
    n = int(round(90 * ease_out((t - 24.12) / 0.8)))
    im = box_caption(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), f"*{n}%* SURVIVE", 870)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def smile_shot(t):
    img = broll("smile", t, SMILE0, SIDE0 - SMILE0)
    return counter(img, t) if 24.03 <= t < 25.80 else img             # the kit caption takes over at 25.90


def side_shot(t):
    if t < MONTAGE[0][0]:                                              # "chemo ke side effects": him over the IV + monitor
        return face_cut(t, broll("ivmon", t, SIDE0, MONTAGE[0][0] - SIDE0), 1.08)
    i = max(k for k in range(len(MONTAGE)) if t >= MONTAGE[k][0])
    t0, name = MONTAGE[i]
    return broll(name, t, t0, 0.8)


def pcrop(img, cx, cy, z):
    """Cover a 1080 x 1152 panel (no stretching); the crop window is kept inside the clip."""
    h0, w0 = img.shape[:2]; sc = max(W / w0, DIVH / h0) * z
    cw, ch = W / sc, DIVH / sc
    cx = min(max(cx, cw / 2), w0 - cw / 2); cy = min(max(cy, ch / 2), h0 - ch / 2)
    M = np.float32([[sc, 0, W / 2 - sc * cx], [0, sc, DIVH / 2 - sc * cy]])
    return cv2.warpAffine(img, M, (W, DIVH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def pshot(name, t, t0, dur, src_t=None):
    rd, ss = BR[name][:2]; cx, cy, z = PANEL[name]
    img = rd.get(ss + max(0.0, t - t0) if src_t is None else src_t)
    return pcrop(img, cx, cy, z * (1.0 + 0.05 * ease((t - t0) / max(0.5, dur))))


def split_panel(t):
    if t < SMILE0:                                                     # leukemia ward -> "1950s": same ward turns to old film
        film = t >= OLD0 + 0.12
        tt = step(t) if film else t
        img = pshot("girl", tt, SPLIT_T0, SMILE0 - SPLIT_T0)
        a = ease((t - OLD0) / 0.3)
        if a > 0:
            img = cv2.resize(old_film(cv2.resize(img, (W, H)), t, a), (W, DIVH), interpolation=cv2.INTER_AREA)
        return img
    if t < SIDE0:
        img = pshot("smile", t, SMILE0, SIDE0 - SMILE0)
        return counter(img, t) if 24.03 <= t < 25.80 else img
    if t < MONTAGE[0][0]:
        return pshot("ivmon", t, SIDE0, MONTAGE[0][0] - SIDE0)
    if t < MONTAGE[1][0]:                                              # "hair fall": speed through the wig coming off (clip 2.75 -> 4.40 s)
        ct = 2.75 + 1.65 * (t - MONTAGE[0][0]) / (MONTAGE[1][0] - MONTAGE[0][0])
        return pshot("wig", t, MONTAGE[0][0], 0.8, src_t=ct)
    if t < MONTAGE[2][0]:
        return pshot("stomach", t, MONTAGE[1][0], 0.7)
    if t < TEMP0:                                                      # tiredness: dark clip, lifted so it reads on a phone
        img = pshot("sleepy", t, MONTAGE[2][0], 0.7).astype(np.float32) / 255
        return np.clip(255 * 1.06 * img ** 0.72, 0, 255).astype(np.uint8)
    return pshot("bald", t, TEMP0, SPLIT_T1 - TEMP0)


def render_split():
    os.makedirs("anim/split", exist_ok=True)
    n = int(round((SPLIT_T1 - SPLIT_T0) * FPS)) + 1
    for i in range(n):
        cv2.imwrite(f"anim/split/{i:05d}.jpg", split_panel(SPLIT_T0 + i / FPS), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("anim/split", n, "frames")


# ---- exercise shot: real face swap. 478 MediaPipe face points on her and on him every frame (swap/lm.npz from swap/landmarks.py);
# his face is cut into ~900 triangles and each one is warped onto the matching triangle of her face, so it takes her head angle,
# jaw, nose and cheeks. In: his face stays, the room turns into her shot around it, the camera pulls back while his face settles
# into her pose. Out: the same backwards, landing on him.
LM = np.load("swap/lm.npz") if os.path.exists("swap/lm.npz") else None
MIRROR = True                                                   # mirrored sits better on her turned head (Mohan, 20 Dec)
E0, E_OUT, E_PULL, E_K = 32.00, 0.35, (32.20, 0.80), (32.12, 0.65)       # in: wave from his face | pull back | face settles on hers
X_PUSH, X_K, X_IN = (33.70, 0.55), (33.80, 0.50), (34.12, 0.30)          # out: push in | face back to his own | wave closes on him
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402,
        318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]


def _tf(M, p):
    M = np.float32(M); return p @ M[:, :2].T + M[:, 2]


def _sim(p, q):
    """2-point similarity p -> q (2x3)."""
    u, v = p[1] - p[0], q[1] - q[0]
    s_ = np.hypot(*v) / np.hypot(*u); a = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0])
    Rm = s_ * np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.c_[Rm, q[0] - Rm @ p[0]].astype(np.float32)


def _anch(P):                                                   # eyes' midpoint, mouth centre
    e = (P[33, :2] + P[133, :2] + P[362, :2] + P[263, :2]) / 4
    return np.float32([e, (P[13, :2] + P[14, :2]) / 2])


def _tri():
    P = LM["his"][5][:468, :2]
    sd = cv2.Subdiv2D((int(P[:, 0].min()) - 5, int(P[:, 1].min()) - 5, int(np.ptp(P[:, 0])) + 10, int(np.ptp(P[:, 1])) + 10))
    for q in P: sd.insert((float(q[0]), float(q[1])))
    idx = []
    for t6 in sd.getTriangleList():
        tri = t6.reshape(3, 2)
        ids = [int(np.argmin(((P - v) ** 2).sum(1))) for v in tri]
        if len(set(ids)) == 3: idx.append(ids)
    return np.int32(idx)


TRI = _tri() if LM is not None else None
_lipmed = {}


def _idx(t):
    ih = min(max(int(round(t * FPS)) - int(LM["his_f0"]), 0), len(LM["his"]) - 1)
    jh = min(max(int(round((BR["gym"][1] + t - GYM0) * FPS)) - int(LM["her_f0"]), 0), len(LM["her"]) - 1)
    return ih, jh


def _his(t, mirror):
    ih, _ = _idx(t)
    P = LM["hism" if mirror else "his"][ih]
    raw = FACE.get(t)
    return (np.ascontiguousarray(raw[:, ::-1]) if mirror else raw), P


def _target(t, Ph, Pr, mirror, k):
    """Where his points go on her frame: k = 0 his own face (similarity-placed), k = 1 her face shape with his mouth movement."""
    S = _sim(_anch(Ph), _anch(Pr))
    own = _tf(S, Ph[:, :2])
    her = Pr[:, :2].copy()
    key = "hism" if mirror else "his"                           # his mouth opening, relative to his average, on her lips
    if key not in _lipmed:
        A = LM[key]; _lipmed[key] = np.median(A[:, LIPS, 1] - A[:, 168:169, 1], 0)          # 168 = between the eyes
    sy = np.hypot(*(_anch(Pr)[1] - _anch(Pr)[0])) / np.hypot(*(_anch(Ph)[1] - _anch(Ph)[0]))
    her[LIPS, 1] += (Ph[LIPS, 1] - Ph[168, 1] - _lipmed[key]) * sy
    return own * (1 - k) + her * k, S


def _swap(src, t, k, mirror):
    raw, Ph = _his(t, mirror)
    _, jh = _idx(t)
    Pr = LM["her"][jh]
    tgt, S = _target(t, Ph, Pr, mirror, k)
    x0, y0 = np.floor(tgt.min(0) - 30).astype(int); x1, y1 = np.ceil(tgt.max(0) + 30).astype(int)
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(src.shape[1], x1), min(src.shape[0], y1)
    rw, rh = x1 - x0, y1 - y0
    out = np.zeros((rh, rw, 3), np.float32); cov = np.zeros((rh, rw), np.float32)
    z = Pr[:, 2] * k + Ph[:, 2] * (1 - k)
    order = np.argsort(-z[TRI].mean(1))                         # far triangles first (her turned head hides its far side)
    for ti in order:
        a, b = Ph[TRI[ti], :2].astype(np.float32), (tgt[TRI[ti]] - (x0, y0)).astype(np.float32)
        bx, by, bw, bh = cv2.boundingRect(b)
        if bw < 1 or bh < 1 or bx < 0 or by < 0 or bx + bw > rw or by + bh > rh: continue
        ax, ay, aw, ah = cv2.boundingRect(a)
        M = cv2.getAffineTransform((a - (ax, ay)).astype(np.float32), (b - (bx, by)).astype(np.float32))
        patch = cv2.warpAffine(raw[ay:ay + ah, ax:ax + aw], M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = np.zeros((bh, bw), np.float32); cv2.fillConvexPoly(m, np.int32(np.round(b - (bx, by))), 1.0, cv2.LINE_AA)
        sl = (slice(by, by + bh), slice(bx, bx + bw))
        out[sl] = out[sl] * (1 - m[..., None]) + patch * m[..., None]; cov[sl] = np.maximum(cov[sl], m)
    base = src[y0:y1, x0:x1]
    ov = tgt[OVAL] - (x0, y0); oc = tgt[[1, 168]].mean(0) - (x0, y0)            # face outline pulled in: his hair/jaw edge never shows
    inner = np.zeros((rh, rw), np.float32)
    cv2.fillPoly(inner, [np.int32(oc + (ov - oc) * np.float32([0.92, 0.88]))], 1.0, cv2.LINE_AA)
    m = cv2.GaussianBlur(cv2.erode(cov, np.ones((5, 5), np.uint8)) * inner, (0, 0), 7.0)
    if k > 0:                                                   # near cheek (towards her ear): his stretched temple/glasses arm fade
        dx = np.sign(tgt[1, 0] - tgt[[33, 263], 0].mean())     # into her own skin from just past his outer eye corner
        eo = tgt[[33, 263], 0][np.argmin(dx * tgt[[33, 263], 0])] - x0
        d = (eo - np.arange(rw, dtype=np.float32)) * dx         # how far past the corner, away from the nose
        m = m * (1 - k * (1 - np.clip(1 - (d - 6) / 34, 0, 1)))[None, :]
    w = m > 0.7
    if w.sum() > 200:                                           # her skin light and colour (LAB mean/std, 65 %), his features
        la = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lb = cv2.cvtColor(base, cv2.COLOR_BGR2LAB).astype(np.float32)
        mu_a, mu_b = la[w].mean(0), lb[w].mean(0)
        g = 0.65 * k + 0.25 * (1 - k)
        la = la + g * (mu_b - mu_a)                             # shift his tone/light to hers, keep his contrast (beard, glasses)
        out = cv2.cvtColor(np.clip(la, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    res = src.copy()
    res[y0:y1, x0:x1] = np.clip(base * (1 - m[..., None]) + out * m[..., None], 0, 255).astype(np.uint8)
    return res


def face_on_gym(src, t, k):
    w = ease((k - 0.2) / 0.5) if MIRROR else 0.0               # starts as filmed (matches the real him), turns mirrored as it settles
    if w <= 0: return _swap(src, t, k, False)
    if w >= 1: return _swap(src, t, k, True)
    return np.clip(_swap(src, t, k, False).astype(np.float32) * (1 - w) + _swap(src, t, k, True).astype(np.float32) * w, 0, 255).astype(np.uint8)


def _gq(t):
    """(camera q: 0 = locked on his face, 1 = normal exercise view), (k: 0 = his own face shape, 1 = her face shape)."""
    qi = ease((t - E_PULL[0]) / E_PULL[1]); ki = ease((t - E_K[0]) / E_K[1])
    qo = 1 - ease((t - X_PUSH[0]) / X_PUSH[1]); ko = 1 - ease((t - X_K[0]) / X_K[1])
    return min(qi, qo), min(ki, ko)


def _view_M(img, cx, cy, zoom):
    ih, iw = img.shape[:2]
    h = ih / zoom; w = h * W / H
    if w > iw: w = iw; h = w * H / W
    cx = min(max(cx, w / 2), iw - w / 2); cy = min(max(cy, h / 2), ih - h / 2)
    return np.float32([[W / w, 0, -(cx - w / 2) * W / w], [0, H / h, -(cy - h / 2) * H / h]])


ZM12 = np.float32([[1.2, 0, (1 - 1.2) * W / 2], [0, 1.2, (1 - 1.2) * H / 2]])


def gym_M(t, src, q):
    """Camera: q = 1 -> normal view of the exercise clip; q = 0 -> her (his) face exactly where his face is in face_full."""
    _, ss, cx = BR["gym"][:3]
    M0 = _view_M(src, cx, src.shape[0] / 2, 1.0 + 0.06 * ease((t - GYM0) / (FACE3 - GYM0)))
    if q >= 1 or LM is None:
        return M0
    ih, jh = _idx(t)
    her_a = _anch(LM["her"][jh])
    A0 = _tf(M0, her_a); A1 = _tf(ZM12, _anch(LM["his"][ih]))
    c = A0.mean(0) * q + A1.mean(0) * (1 - q)
    v0, v1 = A0[1] - A0[0], A1[1] - A1[0]
    L = np.exp(np.log(np.hypot(*v0)) * q + np.log(np.hypot(*v1)) * (1 - q))
    an = np.arctan2(v0[1], v0[0]) * q + np.arctan2(v1[1], v1[0]) * (1 - q)
    d = 0.5 * L * np.float32([np.cos(an), np.sin(an)])
    return _sim(her_a, np.float32([c - d, c + d]))


def gym_shot(t):
    rd, ss = BR["gym"][:2]
    q, k = _gq(t)
    src = face_on_gym(rd.get(ss + max(0.0, t - GYM0)), t, k)
    if 0.02 < q < 0.98:                                                          # light motion blur while the camera moves
        acc = np.zeros((H, W, 3), np.float32)
        for dt in (-1 / 120, 0.0, 1 / 120):
            qq, _ = _gq(t + dt)
            acc += cv2.warpAffine(src, gym_M(t, src, qq), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = acc / 3
    else:
        img = cv2.warpAffine(src, gym_M(t, src, q), (W, H), flags=cv2.INTER_AREA if q >= 0.98 else cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    r_in = lerp(150, 2400, ease((t - E0) / E_OUT)); r_out = lerp(2400, 150, ease((t - X_IN[0]) / X_IN[1]))
    r = min(r_in, r_out)                                                         # radial wave from his face
    if r < 2399:
        ih, _ = _idx(t)
        fc = _tf(ZM12, _anch(LM["his"][ih])).mean(0)
        a = np.clip((r - np.sqrt((xx - fc[0]) ** 2 + ((yy - fc[1]) * 0.85) ** 2)) / 260, 0, 1)[..., None]
        img = face_full(t).astype(np.float32) * (1 - a) + img * a
    return np.clip(img, 0, 255).astype(np.uint8)


def rest(t):
    if 19.40 <= t < GYM0 - 0.01:                                       # kit split view / kit full view here: fx frames unused
        return np.zeros((H, W, 3), np.uint8)
    if t < CROWD0: return face_ww2(t) if t < WW1 + 0.2 else face_full(t)
    if t < GIRL0: return crowd_shot(t)
    if t < SMILE0: return girl_shot(t)
    if t < SIDE0: return smile_shot(t)
    if t < TEMP0: return side_shot(t)
    if t < FACE2: return broll("bald", t, TEMP0, FACE2 - TEMP0)
    if t < GYM0: return face_full(t)
    if t < FACE3: return gym_shot(t)
    return face_full(t)


def in_cutout(t):
    return P0 <= t < BG1 or 11.40 <= t < WW1 + 0.2 or CROWD0 <= t < GIRL0


# ------------------------------------------------------------------ timeline
def frame(t):
    if t < T_MORPH0:
        img = face_on_patient(t)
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
        return old_film(zoom_about(img, open_zoom(t)), t)
    if t < JK_IN0:
        return face_sepia(t)
    if t < JK_IN1 + 0.08:
        return jacket_in(t)
    if t < JK_OUTX - 0.04:
        return cells(t)
    if t < JK_OUT1:
        return jacket_out(t)
    return rest(t)


CAPS = [(0.08, 0.70, "*CHEMOTHERAPY*"), (0.74, 2.90, "LIKE *GENERAL DYER*"), (2.94, 5.60, "KILLS *WITHOUT LOOKING*"),
        (5.78, 6.95, "ALL *DIVIDING* CELLS"), (11.45, 13.15, "FOUND IN *WORLD WAR 2*"), (13.20, 15.80, "FROM *WAR GAS*")]


def draw_caption(img, t, y=870, size=64):
    txt = next((c for a, b, c in CAPS if a - 0.09 <= t < b), None)
    if not txt: return img
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, size); parts = txt.split("*"); ws = [d.textlength(p, font=f) for p in parts]
    x = (W - sum(ws)) / 2
    for i, (p, w) in enumerate(zip(parts, ws)):
        x += w
    sh = Image.new("L", im.size, 0); ds = ImageDraw.Draw(sh); x = (W - sum(ws)) / 2
    for p, w in zip(parts, ws):
        ds.text((x + 2, y + 5), p, font=f, fill=200, anchor="lm"); x += w
    from PIL import ImageFilter
    sh = sh.filter(ImageFilter.GaussianBlur(7))                       # soft drop shadow, no outline
    im = Image.composite(Image.new("RGB", im.size, (0, 0, 0)), im, sh); d = ImageDraw.Draw(im); x = (W - sum(ws)) / 2
    for i, (p, w) in enumerate(zip(parts, ws)):
        d.text((x, y), p, font=f, fill=(232, 40, 52) if i % 2 else (255, 255, 255), anchor="lm"); x += w
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def sheet():
    ts = [0.10, 0.45, 0.65, 0.85, 1.05, 1.30, 1.50, 1.70, 1.85, 2.00, 2.30, 2.45, 2.60, 2.85, 3.15, 3.30, 3.70, 4.40, 5.00, 5.40,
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
    # face check: frozen frame with her eye/mouth points | his face on hers at 1.95 s
    t = 1.95
    fr = iv_shot(t).copy()
    for p in pts_on_patient(t): cv2.circle(fr, (int(p[0]), int(p[1])), 9, (0, 255, 0), -1)
    dbg = np.hstack([fr, face_on_patient(t)])
    cv2.imwrite("fx_align.jpg", cv2.resize(dbg, (1080, 960)), [cv2.IMWRITE_JPEG_QUALITY, 88])


def render_range(n0, n1):
    os.makedirs("anim/fx", exist_ok=True)
    if n0 > 0 and in_cutout((n0 - 1) / FPS) and in_cutout(n0 / FPS):      # warm up the mask smoothing across chunk borders
        person_mask((n0 - 1) / FPS, FACE.get((n0 - 1) / FPS))
    for n in range(n0, n1):
        cv2.imwrite(f"anim/fx/{n:05d}.jpg", frame(n / FPS), [cv2.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    if mode == "sheet":
        sheet()
    elif mode == "split":
        render_split()
    elif mode == "chunk":
        render_range(int(sys.argv[2]), int(sys.argv[3]))
    else:
        N = int(round(END * FPS)); nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        cuts = [0, 40, 80, 130, 190, 250, 324, 345, 365, 390, 420, 455, 490, 518, 565, 636, 718, 793, 850, 900, 926, 968, 1013, N]                    # chunk borders at shot changes (keeps readers sequential)
        cuts = sorted(set(cuts))
        jobs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        procs, q = [], list(jobs)
        while q or procs:
            while q and len(procs) < nw:
                a, b = q.pop(0); procs.append(subprocess.Popen([sys.executable, "fx.py", "chunk", str(a), str(b)]))
            procs[0].wait(); procs.pop(0)
        print("anim/fx", N, "frames")
