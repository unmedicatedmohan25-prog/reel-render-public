"""Close-ups and full frames of the exercise shot -> stills/ (packed encrypted)."""
import os, time, numpy as np, cv2, fx
os.makedirs("stills", exist_ok=True)
def lab(im, s): im = im.copy(); cv2.putText(im, s, (10, 34), 0, 1.0, (0, 0, 0), 5); cv2.putText(im, s, (10, 34), 0, 1.0, (0, 255, 255), 2); return im
T = [31.97, 32.07, 32.13, 32.2, 32.3, 32.4, 32.5, 32.6, 32.7, 32.85, 33.05, 33.3, 33.5, 33.7, 33.8, 33.9, 34.0, 34.1, 34.2, 34.27, 34.33, 34.4, 34.47]
F = {}
for t in T:
    s0 = time.time(); F[t] = fx.frame(t); print(t, round(time.time() - s0, 2), flush=True)
ims = [lab(cv2.resize(F[t], (270, 480), interpolation=cv2.INTER_AREA), f"{t:.2f}") for t in T] + [np.zeros((480, 270, 3), np.uint8)]
cv2.imwrite("stills/seq.jpg", np.vstack([np.hstack(ims[i:i + 8]) for i in (0, 8, 16)]))
cv2.imwrite("stills/full.jpg", np.hstack([cv2.resize(F[t], (540, 960), interpolation=cv2.INTER_AREA) for t in (32.2, 32.6, 33.05, 33.5)]))
rows = []
for dx, sc in ((-0.34, 1.35), (-0.55, 1.35), (-0.45, 1.5)):
    fx.HEAD_DX, fx.HEAD_SCALE = dx, sc; r = []
    for t in (32.95, 33.3, 33.5):
        f = fx.gym_shot(t); src = fx.head_parts(t)[2]; Mh = fx.head_M(t); G = fx._mul(fx.gym_M(t, src, 1.0, Mh), Mh)
        c = fx._tf(G, fx._track()["his"][fx._idx(t)[0]][None])[0].astype(int); x, y = max(0, c[0] - 220), max(0, c[1] - 220)
        r.append(lab(f[y:y + 480, x:x + 480], f"dx {dx} s {sc}"))
    rows.append(np.hstack(r))
cv2.imwrite("stills/close.jpg", np.vstack(rows))
