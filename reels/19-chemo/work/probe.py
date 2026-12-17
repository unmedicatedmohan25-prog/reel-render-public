"""Probe sheets for the chemo hook (runs on GitHub Actions):
probe_iv.jpg   IV clip 0-2.0 s every 0.1 s with a 200 px grid (source 1920x1080 coords) + detected faces
probe_ww2.jpg  candidate shots from the 1942 'What to do in a gas attack' film
probe.json     face boxes found by the OpenCV DNN-free Haar detector (nurse in IV clip, Dyer photo)"""
import json, subprocess, numpy as np, cv2

def grab(path, t, w, h):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()

haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
prof = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
out = {"iv": {}, "dyer": None}

tiles = []
for k in range(21):
    t = k * 0.1
    f = grab("../broll/iv_drip.mp4", t, 1920, 1080)
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    faces = [tuple(map(int, r)) for r in haar.detectMultiScale(g, 1.1, 5, minSize=(120, 120))]
    faces += [tuple(map(int, r)) for r in prof.detectMultiScale(g, 1.1, 5, minSize=(120, 120))]
    out["iv"][f"{t:.1f}"] = faces
    for x in range(0, 1920, 200):
        cv2.line(f, (x, 0), (x, 1080), (0, 255, 255), 1); cv2.putText(f, str(x), (x + 4, 1070), 0, 1.0, (0, 255, 255), 2)
    for y in range(0, 1080, 200):
        cv2.line(f, (0, y), (1920, y), (0, 255, 255), 1); cv2.putText(f, str(y), (4, y + 30), 0, 1.0, (0, 255, 255), 2)
    for (x, y, w, h) in faces:
        cv2.rectangle(f, (x, y), (x + w, y + h), (0, 0, 255), 4)
    cv2.putText(f, f"t={t:.1f}", (20, 80), 0, 2.4, (0, 0, 255), 5)
    tiles.append(cv2.resize(f, (480, 270)))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("probe_iv.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 85])

d = cv2.imread("../broll/dyer.jpg"); g = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
out["dyer"] = [tuple(map(int, r)) for r in haar.detectMultiScale(g, 1.1, 5, minSize=(80, 80))]

rows = []
for s in (130, 140, 160, 250, 260, 316, 326):
    row = []
    for k in range(10):
        t = s + k
        im = cv2.resize(grab("../broll/gas_attack_1942.mp4", t, 640, 480), (192, 144))
        cv2.putText(im, str(t), (4, 18), 0, 0.6, (0, 255, 255), 2); row.append(im)
    rows.append(np.hstack(row))
cv2.imwrite("probe_ww2.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
json.dump(out, open("probe.json", "w"), indent=1)
print(json.dumps(out))
