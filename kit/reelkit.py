"""reelkit: Mohan's reusable Shorts pipeline. One reel.json per reel (in Reels/NN Name/work), one script for every step.

Run from the reel's work folder:  python "<kit>/reelkit.py" <command> [args]

  init                      create raw/ work/ exports/ broll/ + a reel.json to fill in (run inside Reels/NN Name)
  workcopy                  raw -> work/work_1080.mp4 (scale only, NO grade, 9 Mbps) for previews
  transcribe [file]         faster-whisper medium on the raw take(s) -> <name>_words.json (times fixed for the phone's audio offset)
  eyes                      eye close-up strips at both edges of every piece -> eyes.jpg (trim takes where he looks down)
  roughcut                  pieces from reel.json -> cut.mp4 (hard cuts, 20 ms audio fades, hflip if set) + cut_words.txt
  masks                     half-res person masks + faces.json for cut.mp4 (cached; needed for split view)
  sheet [t1,t2,...]         contact sheet with safe-zone guides -> sheet.jpg (defaults: every caption + every layout change)
  render                    full silent render, 4 parallel chunks -> silent.mp4
  render A B                re-render only seconds A..B -> slices/, then splice into silent.mp4
  mix                       voice (from the ORIGINAL phone file, EQ + gain, no compressor) + music + sfx -> mix.wav
  export                    silent.mp4 + mix.wav -> ../exports/<name>.mp4 (1080x1920, crf 18 slow, yuv420p)
  check                     durations, resolution, loudness, caption/cue sanity

reel.json fields: see reel.example.json next to this file.
Layout modes: "split" (panel on top 1152 px, Mohan cut-out below, head over the divider), "full" (his footage full screen),
"panel" (panel full screen, he is off screen: use for lines where he looks away). Changes between modes roll
(split->full: panel rolls up; split->panel: panel grows down over him; full<->panel: panel slides down / up).
All cue times (captions, layout changes, sfx) are WORD times: the kit shows them `lead` seconds early.
"""
import json, os, shutil, subprocess, sys, math
from concurrent.futures import ThreadPoolExecutor
import numpy as np

KIT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(KIT, "assets")
W, H, FPS = 1080, 1920, 30
DIV = 1152                      # top panel = 60 % of the screen
SAFE = dict(top=160, bottom=420, left=60, right=140)
BONE = (236, 228, 214)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def probe(path, entries, stream=None):
    cmd = ["ffprobe", "-v", "error"] + (["-select_streams", stream] if stream else []) + \
          ["-show_entries", entries, "-of", "default=nw=1:nk=1", path]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.split()


def load_cfg():
    c = json.load(open("reel.json", encoding="utf-8"))
    c.setdefault("hflip", False)
    c.setdefault("lead", 0.09)
    c.setdefault("cap_y", 870)
    c.setdefault("cap_size", 64)
    c.setdefault("accent", [196, 58, 72])
    c.setdefault("split_scale", 0.84)
    c.setdefault("head_over", 0.07)
    c.setdefault("roll", 0.35)
    c.setdefault("divider", "bar")
    c.setdefault("layout", [{"t": 0, "mode": "full"}])
    c.setdefault("captions", [])
    c.setdefault("ctas", [])
    c.setdefault("hold_zoom", {"to": 1.2, "in": 3.0})              # opening zoom 1.0 -> 1.2 over 3 s, then held (Mohan, 30 Nov 2026)
    c.setdefault("credits", [])
    c.setdefault("audio", {})
    return c


def pieces_starts(c):
    st = [0.0]
    for s, e in c["pieces"][:-1]:
        st.append(round(st[-1] + e - s, 4))
    return st


def total_dur(c):
    return sum(e - s for s, e in c["pieces"])


# ======================================================================================= init / workcopy / transcribe
def cmd_init():
    for d in ("raw", "work", "exports", "broll", "work/music", "work/sfx"):
        os.makedirs(d, exist_ok=True)
    dst = "work/reel.json"
    if not os.path.exists(dst):
        shutil.copy(os.path.join(KIT, "reel.example.json"), dst)
    print("ready: put the phone file(s) in raw/, then edit work/reel.json and run the kit from work/")


def cmd_workcopy():
    c = load_cfg()
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", c["raw"], "-vf", "scale=1080:-2:flags=lanczos", "-c:v", "libx264",
         "-preset", "veryfast", "-b:v", "9M", "-maxrate", "10M", "-bufsize", "16M", "-c:a", "aac", "-b:a", "192k", "work_1080.mp4"])
    print("work_1080.mp4")


def load_audio(path, sr=16000):
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def av_offset(path):
    """Phone mp4s start the audio 0.1-0.4 s after the video; decoded wavs drop that, so word times come out early."""
    try:
        a = float(probe(path, "stream=start_time", "a:0")[0]); v = float(probe(path, "stream=start_time", "v:0")[0])
        return a - v
    except Exception:
        return 0.0


def cmd_transcribe(paths):
    os.environ.setdefault("PYTHONIOENCODING", "utf-8"); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from faster_whisper import WhisperModel
    c = load_cfg() if os.path.exists("reel.json") else {}
    paths = paths or [c["raw"]]
    m = WhisperModel(os.environ.get("FW_MODEL", "medium"), device="cpu", compute_type="int8", cpu_threads=int(os.environ.get("FW_THREADS", "3")))
    for p in paths:
        off = av_offset(p)
        segs, _ = m.transcribe(load_audio(p), language="hi", vad_filter=True, condition_on_previous_text=False,
                               word_timestamps=True, initial_prompt="Umm, uh, matlab, haan. Main... main bolta hu, phir se.")
        data = []
        print(f"=== {p}  (audio offset {off:+.3f} s added)")
        for s in segs:
            ws = [(round(w.start + off, 2), round(w.end + off, 2), w.word) for w in s.words]
            data.append({"start": round(s.start + off, 2), "end": round(s.end + off, 2), "text": s.text, "words": ws})
            print(f"[{s.start + off:7.2f}-{s.end + off:7.2f}] {s.text}")
        out = os.path.splitext(os.path.basename(p))[0] + "_words.json"
        json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("->", out)


# ======================================================================================= rough cut
def cmd_roughcut():
    c = load_cfg(); P = c["pieces"]; F = 0.02
    fc = []
    vf = ",hflip" if c["hflip"] else ""
    for i, (s, e) in enumerate(P):
        d = e - s
        fc.append(f"[0:v]trim={s}:{e},setpts=PTS-STARTPTS,fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,"
                  f"crop={W}:{H}{vf},format=yuv420p[v{i}]")
        fc.append(f"[0:a]atrim={s}:{e},asetpts=PTS-STARTPTS,aresample=48000,afade=t=in:d={F},afade=t=out:st={d - F:.3f}:d={F}[a{i}]")
    n = len(P)
    fc.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]")
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", c["raw"], "-filter_complex", ";".join(fc), "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-preset", "veryfast", "-b:v", "9M", "-threads", "2", "-c:a", "aac", "-b:a", "192k", "cut.mp4"])
    st = pieces_starts(c)
    print("piece starts (output s):", st, " total", round(total_dur(c), 2))
    wf = os.path.splitext(os.path.basename(c["raw"]))[0] + "_words.json"
    if os.path.exists(wf):                                     # transcript in OUTPUT time, for writing captions / cues
        lines = []
        for seg in json.load(open(wf, encoding="utf-8")):
            for a, b, w in seg["words"]:
                for (s, e), o in zip(P, st):
                    if s <= a < e:
                        lines.append(f"{a - s + o:7.2f}  {w.strip()}")
        open("cut_words.txt", "w", encoding="utf-8").write("\n".join(lines))
        print("cut_words.txt (word times in reel time)")


def cmd_eyes():
    import cv2
    c = load_cfg(); rows = []
    for k, (s, e) in enumerate(c["pieces"]):
        ts = [s + i * 0.1 for i in range(6)] + [e - 0.5 + i * 0.1 for i in range(6)]
        tiles = []
        for t in ts:
            raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", c["raw"], "-frames:v", "1",
                                  "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}" + (",hflip" if c["hflip"] else ""),
                                  "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
            if len(raw) < W * H * 3:
                tiles.append(np.zeros((200, 300, 3), np.uint8)); continue
            f = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            crop = cv2.resize(f[420:820, 240:840], (300, 200))
            cv2.putText(crop, f"{t:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(crop)
        row = np.hstack(tiles)
        cv2.putText(row, f"piece {k}", (6, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        rows.append(row)
    cv2.imwrite("eyes.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("eyes.jpg: left half = first 0.5 s of each piece, right half = last 0.5 s (crop box 240-840 x 420-820, adjust if needed)")


# ======================================================================================= masks
def model_path():
    p = os.path.join(ASSETS, "selfie_multiclass.tflite")
    if not os.path.exists(p):
        sys.exit("missing assets/selfie_multiclass.tflite (download selfie_multiclass_256x256.tflite from storage.googleapis.com)")
    return p


def cmd_masks():
    import cv2, mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    w, h = W // 2, H // 2
    os.makedirs("masks", exist_ok=True)
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=model_path()), running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
    dec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", "cut.mp4", "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    prev, faces, n = None, [], 0
    old = json.load(open("masks/faces.json")) if os.path.exists("masks/faces.json") and "--fresh" not in sys.argv else []
    c = load_cfg(); R = Reel(c)
    cuts = set(int(round(s * FPS)) for s in pieces_starts(c))
    def needed(k):                                                   # masks only where he is in split view (~1 frame/s on 4 cores)
        A, B, q = R.state(k / FPS)
        return "split" in (A["mode"], B["mode"] if q > 0 else A["mode"])
    while True:
        buf = dec.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if not needed(n):
            faces.append({"chin": None, "cx": None, "head_top": None}); prev = None; n += 1
            continue
        if n < len(old) and old[n]["head_top"] is not None and os.path.exists(f"masks/{n:05d}.png"):   # cached (--fresh redoes all)
            faces.append(old[n]); prev = cv2.imread(f"masks/{n:05d}.png", 0).astype(np.float32) / 255; n += 1
            continue
        rgb = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        res = seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(n * 1000 / FPS))
        m = [np.squeeze(x.numpy_view()) for x in res.confidence_masks]
        a = 1.0 - cv2.resize(m[0], (w, h), interpolation=cv2.INTER_LINEAR)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        a = np.clip((cv2.ximgproc.guidedFilter(g, a.astype(np.float32), 8, 1e-4) - 0.2) / 0.55, 0, 1)
        if prev is not None and n not in cuts:                       # temporal smoothing, reset on every hard cut
            a = 0.6 * a + 0.4 * prev
        prev = a
        cv2.imwrite(f"masks/{n:05d}.png", (a * 255).astype(np.uint8))
        face = cv2.resize(m[3], (w, h)) > 0.5
        ys, xs = np.nonzero(face); top = np.nonzero((a > 0.5).any(1))[0]
        faces.append({"chin": float(np.percentile(ys, 85)) * 2 if len(ys) else None,
                      "cx": float(np.median(xs)) * 2 if len(xs) else None,
                      "head_top": float(top[0]) * 2 if len(top) else None})
        n += 1
    json.dump(faces, open("masks/faces.json", "w"))
    print("masks:", n, "frames")


# ======================================================================================= compositor
class Reel:
    def __init__(self, c):
        import cv2
        from PIL import ImageFont
        self.cv2, self.c = cv2, c
        self.N = int(round(total_dur(c) * FPS))
        self.T = self.N / FPS
        self.lead = c["lead"]
        self.acc = tuple(c["accent"])
        self.faces = json.load(open("masks/faces.json")) if os.path.exists("masks/faces.json") else None
        self.starts = pieces_starts(c)
        self.fontfile = os.path.join(ASSETS, "Satoshi-Black.otf")
        self.ImageFont = ImageFont
        self._font, self._cap, self._ht, self._src = {}, {}, {}, {}
        lay = sorted(c["layout"], key=lambda s: s["t"])
        self.segs = []
        for i, s in enumerate(lay):
            s = dict(s); s["t0"] = 0.0 if i == 0 else s["t"] - self.lead
            s["t1"] = (lay[i + 1]["t"] - self.lead) if i + 1 < len(lay) else self.T + 1
            self.segs.append(s)

    # ---------------------------------------------------------------- layout state
    def seg_at(self, t):
        for i, s in enumerate(self.segs):
            if t < s["t1"]:
                return i
        return len(self.segs) - 1

    def state(self, t):
        """(segA, segB, q): q = 0 -> fully segA, 1 -> fully segB (during a roll around a boundary)."""
        i = self.seg_at(t); R = self.c["roll"]
        a = self.segs[i]
        if i + 1 < len(self.segs):                                   # a segment's own "roll" sets the change INTO it
            b = self.segs[i + 1]; r = b.get("roll", R)
            if a["mode"] != b["mode"] and t > a["t1"] - r / 2 and not b.get("cut"):
                return a, b, ease((t - (a["t1"] - r / 2)) / r)
        if i > 0:
            r = a.get("roll", R)
            if a["mode"] != self.segs[i - 1]["mode"] and t < a["t0"] + r / 2 and not a.get("cut"):
                return self.segs[i - 1], a, ease((t - (a["t0"] - r / 2)) / r)
        return a, a, 0.0

    # ---------------------------------------------------------------- sources
    def face_frame(self, k):
        if not hasattr(self, "_fdec") or self._fpos != k:
            if hasattr(self, "_fdec"):
                self._fdec.kill()
            self._fdec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{k / FPS:.4f}", "-i", "cut.mp4",
                                           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._fpos = k
        raw = self._fdec.stdout.read(W * H * 3)
        self._fpos += 1
        if len(raw) < W * H * 3:
            return self._flast if hasattr(self, "_flast") else np.zeros((H, W, 3), np.float32)
        self._flast = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32)
        return self._flast

    def mask(self, k):
        k = min(k, len(self.faces) - 1) if self.faces else k
        m = self.cv2.imread(f"masks/{k:05d}.png", 0)
        if m is None:
            sys.exit("no masks/: run `masks` first (split view needs them)")
        return self.cv2.resize(m, (W, H), interpolation=self.cv2.INTER_LINEAR).astype(np.float32) / 255

    def piece(self, t):
        for i in range(len(self.starts) - 1, -1, -1):
            if t >= self.starts[i]:
                return i
        return 0

    def head_top(self, p):
        if p not in self._ht:
            a = int(self.starts[p] * FPS) + 2
            b = int((self.starts[p + 1] if p + 1 < len(self.starts) else self.T) * FPS) - 2
            v = [self.faces[n]["head_top"] for n in range(a, min(b, len(self.faces)), 3) if self.faces[n]["head_top"] is not None]
            self._ht[p] = float(np.median(v)) if v else 300.0
        return self._ht[p]

    def cover(self, img, h):
        cv2 = self.cv2
        ih, iw = img.shape[:2]; s = max(W / iw, h / ih)
        r = cv2.resize(img, (max(W, int(round(iw * s))), max(h, int(round(ih * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - W) // 2
        return r[y0:y0 + h, x0:x0 + W].astype(np.float32)

    def panel_src(self, seg, t):
        """Raw panel picture (any size) for layout segment `seg` at reel time t."""
        src = seg.get("src")
        if not src:
            return np.full((DIV, W, 3), 18, np.float32)
        rel = max(0.0, t - seg["t0"])
        ext = os.path.splitext(src)[1].lower()
        if os.path.isdir(src):                                       # animation frames: 00000.jpg = first frame of this segment
            k = max(0, int(round((t - seg["t0"]) * FPS)) + seg.get("frame_offset", 0))   # may start before t0 (roll-in)
            for d in range(0, 60):
                for q in (k - d, k + d):
                    p = os.path.join(src, f"{q:05d}.jpg")
                    if os.path.exists(p):
                        return self.cv2.imread(p).astype(np.float32)
            return np.zeros((DIV, W, 3), np.float32)
        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            key = ("img", src)
            if key not in self._src:
                self._src[key] = self.cv2.imread(src).astype(np.float32)
            im = self._src[key]; z = 1.0 + 0.06 * ease(rel / max(0.1, seg["t1"] - seg["t0"]))   # slow push-in
            ih, iw = im.shape[:2]; cw, ch = int(iw / z), int(ih / z)
            return im[(ih - ch) // 2:(ih - ch) // 2 + ch, (iw - cw) // 2:(iw - cw) // 2 + cw]
        # video: stream sequentially, restart with -ss on a jump
        sp, ss = seg.get("speed", 1.0), seg.get("ss", 0.0)
        k = int(round(rel * sp * FPS))
        key = ("vid", id(seg))
        d = self._src.get(key)
        if d is None or k < d["pos"] - 1 or k > d["pos"] + 90:
            if d: d["p"].kill()
            iw, ih = map(int, probe(src, "stream=width,height", "v:0")[:2])
            sc = min(1.0, 1920 / max(iw, ih))
            dw, dh = int(iw * sc) // 2 * 2, int(ih * sc) // 2 * 2
            p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{ss + k / (FPS):.4f}", "-i", src, "-vf",
                                  f"fps={FPS},scale={dw}:{dh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            d = self._src[key] = {"p": p, "pos": k, "last": None, "wh": (dw, dh)}
        dw, dh = d["wh"]
        while d["pos"] <= k:
            raw = d["p"].stdout.read(dw * dh * 3)
            if len(raw) < dw * dh * 3:
                d["pos"] = k + 1; break
            d["last"] = np.frombuffer(raw, np.uint8).reshape(dh, dw, 3).astype(np.float32); d["pos"] += 1
        return d["last"] if d["last"] is not None else np.zeros((DIV, W, 3), np.float32)

    def panel(self, seg, t, h):
        return self.cover(self.panel_src(seg, t), h)

    # ---------------------------------------------------------------- him
    def person(self, full, a, t, p):
        """His footage scaled 1 -> split_scale as p -> 1, hair top `head_over` of the screen above the divider.
        Side strips continue the frame's own edge pixels (no blur bars, no mirroring)."""
        cv2 = self.cv2
        s = 1 - (1 - self.c["split_scale"]) * p
        ps = float(self.c.get("piece_scale", {}).get(str(self.piece(t)), 1.0))   # punch-in per piece (hides jump cuts in split)
        s *= 1 + (ps - 1) * p
        pw, ph = int(round(W * s)), int(round(H * s)); x0 = (W - pw) // 2
        per = cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA)
        pa = cv2.resize(a, (pw, ph), interpolation=cv2.INTER_AREA)
        y0 = int(round(p * (DIV - self.c["head_over"] * H - self.head_top(self.piece(t)) * s)))
        ext = cv2.copyMakeBorder(per, 0, 0, x0, W - pw - x0, cv2.BORDER_REPLICATE)
        if x0 > 0:                                                   # only the two side strips: vertical blur at 1/4 height
            for xa, xb in ((0, x0 + 6), (x0 + pw - 6, W)):
                s_ = ext[:, xa:xb]
                sm = cv2.resize(s_, (xb - xa, ph // 4), interpolation=cv2.INTER_AREA)
                side = cv2.resize(cv2.GaussianBlur(sm, (1, 0), sigmaX=0.1, sigmaY=45 / 4), (xb - xa, ph), interpolation=cv2.INTER_LINEAR)
                xs = np.arange(xa, xb)
                inside = np.clip(np.minimum(xs - x0, x0 + pw - xs) / 6.0 + 1, 0, 1)[None, :, None]
                dist = np.clip(np.maximum(x0 - xs, xs - (x0 + pw)) / max(x0, 1), 0, 1)[None, :, None]
                ext[:, xa:xb] = inside * s_ + (1 - inside) * side * (1 - 0.25 * dist)
        am = cv2.copyMakeBorder(pa, 0, 0, x0, W - pw - x0, cv2.BORDER_CONSTANT, value=0)
        img = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32)
        ys, ye = max(0, y0), min(H, y0 + ph)
        img[ys:ye] = ext[ys - y0:ye - y0]; al[ys:ye] = am[ys - y0:ye - y0]
        if ye < H: img[ye:] = ext[-1:]
        if ys > 0: img[:ys] = ext[:1]
        return img, al

    def opening_zoom(self, img, t):
        if not self.c.get("open_zoom", True) or self.segs[0]["mode"] != "full" or t >= 2.5:
            return img
        z = 1.0 + 0.08 * ease(t / 2.5)
        M = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * 820]])
        return self.cv2.warpAffine(img, M, (W, H), flags=self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REFLECT)

    def divider(self, canvas, y, t):
        if y >= H - 9 or y <= 9:
            return
        a = self.acc[::-1]
        if self.c["divider"] == "bar":                               # divider = playback bar
            b0, b1 = y - 7, y + 7
            canvas[b0:b1] = canvas[b0:b1] * 0.25 + np.array([120, 120, 120], np.float32) * 0.75
            xr = int(W * t / self.T)
            if xr > 0: canvas[b0:b1, :xr] = a
            self.cv2.circle(canvas, (max(15, xr), y), 15, a, -1, self.cv2.LINE_AA)
        else:                                                        # plain line; "divider_color" [r,g,b] overrides the accent
            canvas[y - 2:y + 2] = tuple(self.c.get("divider_color", self.acc))[::-1]

    def split_canvas(self, k, t, seg, full, roll_up=0.0, grow=0.0, seg_next=None, person_p=1.0):
        """Split frame. roll_up 0..1 = panel rolls up off the top (towards full view);
        grow 0..1 = panel grows down over him (towards full-screen panel)."""
        cv2 = self.cv2
        a = self.mask(k)
        per, am = self.person(full, a, t, person_p)
        h = int(round(DIV + (H - DIV) * grow)); dh = h - DIV
        if dh > 0:                                                   # he slides down with the divider
            per = np.concatenate([np.repeat(per[:1], dh, 0), per[:H - dh]], 0)
            am = np.concatenate([np.zeros((dh, W), np.float32), am[:H - dh]], 0)
        canvas = per.copy()
        pan = self.panel(seg, t, h)
        if seg_next is not None and grow > 0:                        # different source for the full-screen panel: crossfade
            pan = pan * (1 - grow) + self.panel(seg_next, t, h) * grow
        off = int(round(DIV * roll_up))
        bottom = h - off
        if bottom > 0:
            canvas[:bottom] = pan[off:h]
        self.divider(canvas, bottom, t)
        y1 = min(H, max(0, bottom) + 10)                             # blend only rows where his cut-out overlaps the panel
        rows = np.nonzero(am[:y1].max(1) > 0)[0] if y1 > 0 else []
        if len(rows) == 0:
            return canvas
        reg = slice(max(0, rows[0] - 8), y1)
        kk = cv2.GaussianBlur(cv2.erode(am[reg], np.ones((5, 5), np.uint8)), (0, 0), 1.2)[..., None]
        canvas[reg] = kk * per[reg] + (1 - kk) * canvas[reg]
        return canvas

    def base(self, k):
        t = k / FPS
        A, B, q = self.state(t)
        ma, mb = A["mode"], B["mode"]
        need_face = "split" in (ma, mb) or "full" in (ma, mb)
        full = self.face_frame(k) if need_face else None
        if q <= 0 or ma == mb:
            m, seg = ma, A
            if m == "full":
                return self.opening_zoom(full, t)
            if m == "panel":
                return self.panel(seg, t, H)
            return self.split_canvas(k, t, seg, full)
        pair = (ma, mb)
        if pair in (("split", "full"), ("full", "split")):
            r = q if ma == "split" else 1 - q
            seg = A if ma == "split" else B
            return self.split_canvas(k, t, seg, full, roll_up=r, person_p=1 - r)
        if pair in (("split", "panel"), ("panel", "split")):
            g = q if ma == "split" else 1 - q
            sseg, pseg = (A, B) if ma == "split" else (B, A)
            nxt = pseg if pseg.get("src") != sseg.get("src") else None
            if g >= 0.999:
                return self.panel(pseg, t, H)
            return self.split_canvas(k, t, sseg, full, grow=g, seg_next=nxt)
        # full <-> panel: panel slides down over him / back up ("fade": true on the panel/full segment = soft crossfade)
        g = q if ma == "full" else 1 - q
        pseg = B if ma == "full" else A
        if A.get("fade") or B.get("fade"):
            return self.opening_zoom(full, t) * (1 - g) + self.panel(pseg, t, H) * g
        out = self.opening_zoom(full, t).copy(); hh = int(round(H * g))
        if hh > 0:
            out[:hh] = self.panel(pseg, t, H)[H - hh:]
        return out

    # ---------------------------------------------------------------- text
    def font(self, sz):
        if sz not in self._font:
            self._font[sz] = self.ImageFont.truetype(self.fontfile, sz)
        return self._font[sz]

    def styled(self, text, sz):
        from PIL import Image, ImageDraw, ImageFilter
        f = self.font(sz); parts, hl = [], False
        for ch in text.split("*"):
            if ch: parts.append((ch, hl))
            hl = not hl
        d0 = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        if self.c.get("cap_style") == "box":                           # white words, black outline; keyword white on a solid accent box
            return self.styled_box(parts, sz, f, d0)
        lay = Image.new("RGBA", (int(sum(d0.textlength(p, font=f) for p, _ in parts)) + 60, sz + 60), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay); x = 30
        sw = int(round(self.c.get("cap_stroke", 0) * sz / 64))          # black outline for contrast ("cap_stroke" px at size 64)
        white = tuple(self.c.get("cap_white", BONE))
        for p, hh in parts:
            d.text((x, 18), p, font=f, fill=(self.acc if hh else white) + (255,), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
            x += d.textlength(p, font=f)
        al = Image.fromarray(np.array(lay)[..., 3])
        wide = Image.new("RGBA", lay.size, (0, 0, 0, 0)); wide.putalpha(al.filter(ImageFilter.GaussianBlur(12)).point(lambda v: min(255, int(v * 1.6))))
        tight = Image.new("RGBA", lay.size, (0, 0, 0, 0)); tight.putalpha(al.filter(ImageFilter.GaussianBlur(3)).point(lambda v: min(255, int(v * 1.2))))
        out = Image.new("RGBA", lay.size, (0, 0, 0, 0))   # heavy soft shadow + tight contact shadow, no outline
        out.alpha_composite(wide, (0, 5)); out.alpha_composite(tight, (0, 3)); out.alpha_composite(lay)
        return out

    def styled_box(self, parts, sz, f, d0):
        """cap_style "box": readable on any background (sepia, white walls, dark rooms)."""
        from PIL import Image, ImageDraw, ImageFilter
        px, py, gap = int(sz * 0.22), int(sz * 0.12), int(sz * 0.10)
        sw = max(2, int(round(sz * 0.085)))
        bb = d0.textbbox((0, 0), "HG", font=f)                        # cap-height box so every box is the same size
        th = bb[3] - bb[1]
        segs = []
        for p, hh in parts:
            p2 = p.strip() if hh else p
            if p2: segs.append((p2, hh))
        widths = [d0.textlength(p, font=f) + (2 * px + 2 * gap if hh else 0) for p, hh in segs]
        Wd, Hd = int(sum(widths)) + 80, th + 2 * py + 80
        lay = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); boxes = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
        txt = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); d = ImageDraw.Draw(txt); db = ImageDraw.Draw(boxes)
        x, top = 40, 40 + py; ytxt = top - bb[1]
        for (p, hh), w in zip(segs, widths):
            if hh:
                x0 = x + gap
                db.rounded_rectangle((x0, top - py, x0 + w - 2 * gap, top + th + py), int(sz * 0.16), fill=self.acc + (255,))
                d.text((x0 + px, ytxt), p, font=f, fill=(255, 255, 255, 255))
            else:
                d.text((x, ytxt), p, font=f, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
            x += w
        al = Image.fromarray(np.maximum(np.array(boxes)[..., 3], np.array(txt)[..., 3]))
        sh = Image.new("RGBA", lay.size, (0, 0, 0, 0)); sh.putalpha(al.filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.75)))
        lay.alpha_composite(sh, (0, 6)); lay.alpha_composite(boxes); lay.alpha_composite(txt)
        return lay

    def put(self, canvas, lay, cx, cy, p, al, scale=None):
        from PIL import Image
        sc = 0.86 + 0.14 * p if scale is None else scale
        fit = min(1.0, (W - SAFE["left"] - SAFE["right"] - 30) / lay.width)
        im = lay.resize((max(1, int(lay.width * sc * fit)), max(1, int(lay.height * sc * fit))), Image.LANCZOS)
        a = np.array(im); a[..., 3] = (a[..., 3] * al).astype(np.uint8)
        canvas.alpha_composite(Image.fromarray(a), (int(cx - im.width / 2), int(cy - im.height / 2)))

    def pill(self, text, sub, fill):
        from PIL import Image, ImageDraw, ImageFilter
        key = ("pill", text, sub, fill)
        if key in self._cap: return self._cap[key]
        f = self.font(40); d0 = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        w, h = int(d0.textlength(text, font=f)) + 64, 84
        top, w2 = 0, w
        if sub:
            top = 46; w2 = max(w, int(d0.textlength(sub.replace("*", ""), font=self.font(30))) + 20)
        lay = Image.new("RGBA", (w2 + 40, h + top + 40), (0, 0, 0, 0)); ox = 20 + (w2 - w) // 2
        sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((ox, top + 26, ox + w, top + 26 + h), h // 2, fill=(0, 0, 0, 140))
        lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(9)))
        if sub:
            sl = self.styled(sub, 30); lay.alpha_composite(sl, (20 + (w2 - sl.width) // 2, -12))
        d = ImageDraw.Draw(lay)
        d.rounded_rectangle((ox, top + 20, ox + w, top + 20 + h), h // 2, fill=fill)
        d.text((ox + 32, top + 38), text, font=f, fill=(255, 255, 255, 255))
        self._cap[key] = lay; return lay

    def overlays(self, img, t):
        L = self.lead; cx = (SAFE["left"] + W - SAFE["right"]) / 2
        for cap in self.c["captions"]:
            s, e, text = cap[:3]; opt = cap[3] if len(cap) > 3 else {}
            big = opt.get("big", 1.0)
            s, e = s - L, e - L
            if s <= t < e:
                key = (text, big)
                if key not in self._cap:
                    self._cap[key] = self.styled(text, int(self.c["cap_size"] * big))
                p = ease((t - s) / 0.2)
                cy = self.c["cap_y"]                                   # "cap_y_split": caption row while the layout is split
                if "cap_y_split" in self.c and self.segs[self.seg_at(max(0.0, cap[0]))]["mode"] == "split":
                    cy = self.c["cap_y_split"]
                if big > 1.0:                                          # emphasis word: overshoot pop (1.0 -> 1.15 -> 1.0)
                    q = min(max((t - s) / 0.32, 0), 1)
                    pp = 1 + 0.15 * math.sin(math.pi * q) * (1 - q * 0.3) if q < 1 else 1
                    self.put(img, self._cap[key], cx, cy, 1.0, ease((t - s) / 0.12) * ease((e - t) / 0.15), scale=pp * (0.86 + 0.14 * p))
                else:
                    self.put(img, self._cap[key], cx, cy, p, p * ease((e - t) / 0.15))
        for cta in self.c["ctas"]:                                     # on-screen only CTAs (never spoken)
            s, e = cta["t0"] - L, cta["t1"] - L
            if s <= t < e:
                p = ease((t - s) / 0.25); al = p * ease((e - t) / 0.25)
                tap = cta.get("tap")
                done = tap is not None and t >= tap - L + 0.06
                txt = cta.get("done_text", "SUBSCRIBED") if done else cta["text"]
                fill = (90, 90, 96, 255) if done else tuple(cta.get("color", [204, 40, 48])) + (255,)
                press = 1 - 0.08 * math.sin(math.pi * min(max((t - (tap or -9) + L) / 0.12, 0), 1)) if tap else 1
                self.put(img, self.pill(txt, cta.get("sub"), fill), W // 2, cta.get("y", 300), p * press, al)
        for cr in self.c["credits"]:                                   # small clip credit, left edge; "y" sets the row (top-left: ~170)
            s, e = cr["t0"] - L, cr["t1"] - L
            if s <= t < e:
                key = ("cr", cr["text"])
                if key not in self._cap:
                    self._cap[key] = self.styled(cr["text"], 24)
                lay = self._cap[key]; a = ease((t - s) / 0.2) * ease((e - t) / 0.2)
                from PIL import Image
                arr = np.array(lay); arr[..., 3] = (arr[..., 3] * a * 0.85).astype(np.uint8)
                img.alpha_composite(Image.fromarray(arr), (SAFE["left"] - 20, cr.get("y", DIV - 70)))

    def countdown(self, img, t):
        """Small clock + seconds left (int(T - t): 41, 40 ... 0), replaces the playback-bar divider. Kept inside the safe zone."""
        cd = self.c.get("countdown")
        if not cd:
            return
        from PIL import Image, ImageDraw, ImageFilter
        fr = cd.get("from")                                          # "from": 10 -> counts 10..0 over the FIRST 10 s, then fades out
        if fr:
            if t >= fr + 0.6:
                return
            n = max(0, int(math.ceil(fr - t - 1e-6)))
        else:
            n = max(0, int(self.T - t))
        key = ("cd", n)
        if key not in self._cap:
            f = self.font(cd.get("size", 34)); txt = str(n)
            numcol = tuple(self.acc) + (255,) if fr and n <= 3 else (255, 255, 255, 255)
            d0 = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
            tw = int(d0.textlength("00", font=f)); h = int(cd.get("size", 34) * 1.55); w = tw + h + 26
            lay = Image.new("RGBA", (w + 24, h + 24), (0, 0, 0, 0))
            sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
            ImageDraw.Draw(sh).rounded_rectangle((12, 15, 12 + w, 15 + h), h // 2, fill=(0, 0, 0, 120))
            lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)))
            d = ImageDraw.Draw(lay)
            d.rounded_rectangle((12, 12, 12 + w, 12 + h), h // 2, fill=(20, 16, 24, 175))
            r = h * 0.3; cx, cy = 12 + h * 0.55, 12 + h / 2                  # clock icon
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 255, 255, 255), width=3)
            d.line((cx, cy, cx, cy - r * 0.6), fill=(255, 255, 255, 255), width=3)
            d.line((cx, cy, cx + r * 0.5, cy), fill=self.acc + (255,), width=3)
            d.text((12 + h + 4 + tw, cy + 1), txt, font=f, fill=numcol, anchor="rm")
            self._cap[key] = lay
        lay = self._cap[key]
        if fr and t > fr:                                            # fade out after 0
            arr = np.array(lay); arr[..., 3] = (arr[..., 3] * (1 - ease((t - fr) / 0.6))).astype(np.uint8)
            lay = Image.fromarray(arr)
        img.alpha_composite(lay, (int(cd.get("x", 930) - lay.width), int(cd.get("y", 175))))

    def held_zoom(self, img, t):
        """"hold_zoom": {"to": 1.2, "in": 3.0, "cy": 960} -> zoom 1.0 -> to over the first `in` s, then held for the whole reel."""
        hz = self.c.get("hold_zoom")
        if not hz:
            return img
        z = 1.0 + (hz.get("to", 1.05) - 1.0) * ease(min(1.0, t / hz.get("in", 3.0)))
        A, B, q = self.state(t)                                        # "nozoom": pre-rendered frames that already contain the zoom
        za, zb = (1.0 if A.get("nozoom") else z), (1.0 if B.get("nozoom") else z)
        z = za + (zb - za) * q                                         # rolls between zoomed and nozoom segments blend the zoom
        if z <= 1.0001:
            return img
        cy = hz.get("cy", H / 2)
        M = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * cy]])
        return self.cv2.warpAffine(img, M, (W, H), flags=self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REFLECT)

    def pole_flag(self, st, t):
        """"pole": true sticker: silver pole with a gold finial, the flag image waving off its top (no card)."""
        from PIL import Image, ImageDraw, ImageFilter
        cv2 = self.cv2
        key = ("flagsrc", st["file"], st.get("w", 150))
        w = st.get("w", 150)
        if key not in self._cap:
            im = cv2.imread(st["file"], cv2.IMREAD_UNCHANGED)
            if im.shape[2] == 3: im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
            h = int(round(im.shape[0] * w / im.shape[1]))
            self._cap[key] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        fl = self._cap[key]; h = fl.shape[0]
        pad, pw = 30, 9; PH = int(h * st.get("pole_h", 2.5))
        cw, ch = w + pw + 2 * pad + 20, PH + 2 * pad
        out = np.zeros((ch, cw, 4), np.float32)
        # waving flag: vertical sine displacement growing away from the pole + soft fold shading
        xs = np.arange(w, dtype=np.float32); u = xs / w
        ph = 2 * np.pi * (1.1 * u) - 5.0 * t
        dy = 9 * np.sin(ph) * u ** 1.2; shade = 1 + 0.16 * np.cos(ph) * u
        mx = np.tile(xs, (h + 24, 1)); my = np.arange(h + 24, dtype=np.float32)[:, None] - 12 - dy[None, :]
        wf = cv2.remap(fl, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        wf[..., :3] *= shade[None, :, None]
        fx, fy = pad + pw + 1, pad + 14 - 12
        out[fy:fy + h + 24, fx:fx + w] = wf
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
        d = ImageDraw.Draw(img)
        px0 = pad
        for i in range(pw):                                            # pole: cylindrical grey gradient
            v = int(150 + 95 * math.sin(math.pi * (i + 0.5) / pw) ** 0.6)
            d.line((px0 + i, pad + 6, px0 + i, pad + PH), fill=(v, v, v + 4, 255))
        d.ellipse((px0 - 4, pad - 6, px0 + pw + 4, pad + 8), fill=(214, 172, 74, 255))
        d.ellipse((px0, pad - 3, px0 + 5, pad + 2), fill=(255, 236, 170, 255))
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0)); sh.putalpha(img.getchannel("A").point(lambda v: int(v * 0.5)))
        sh = Image.merge("RGBA", (*Image.new("RGB", img.size, (0, 0, 0)).split(), sh.getchannel("A")))
        lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(7)), (3, 6)); lay.alpha_composite(img)
        gm = img.getchannel("A").filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(9))
        glow = Image.merge("RGBA", (*Image.new("RGB", img.size, (255, 214, 120)).split(), gm))
        return lay, glow

    def stickers(self, img, t):
        """"stickers": [{"file", "t0", "t1", "x" (right edge), "y" (top), "w", "pop": word time}] -> small static image card
        (rounded, thin white border, soft shadow). At "pop": scale bounce + warm glow ring + a few confetti bits."""
        from PIL import Image, ImageDraw, ImageFilter
        L = self.lead
        for st in self.c.get("stickers", []):
            s, e = st["t0"] - L, st["t1"] - L
            if not (s <= t < e):
                continue
            key = ("st", st["file"], st.get("w", 150))
            if st.get("pole"):                                         # flag on a pole, gently waving (redrawn every frame)
                lay, glow = self.pole_flag(st, t)
            elif key not in self._cap:
                im = Image.open(st["file"]).convert("RGBA"); w = st.get("w", 150); h = int(round(im.height * w / im.width))
                im = im.resize((w, h), Image.LANCZOS); bd, pad = 5, 30
                card = Image.new("RGBA", (w + 2 * bd, h + 2 * bd), (0, 0, 0, 0))
                ImageDraw.Draw(card).rounded_rectangle((0, 0, card.width - 1, card.height - 1), 14, fill=(246, 244, 240, 255))
                m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), 10, fill=255)
                card.paste(im, (bd, bd), m)
                lay = Image.new("RGBA", (card.width + 2 * pad, card.height + 2 * pad), (0, 0, 0, 0))
                sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
                ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 6, pad + card.width, pad + 6 + card.height), 14, fill=(0, 0, 0, 130))
                lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(8))); lay.alpha_composite(card, (pad, pad))
                glow = Image.new("RGBA", lay.size, (0, 0, 0, 0))
                ImageDraw.Draw(glow).rounded_rectangle((pad - 6, pad - 6, pad + card.width + 6, pad + card.height + 6), 18, outline=(255, 214, 120, 255), width=8)
                self._cap[key] = (lay, glow.filter(ImageFilter.GaussianBlur(7)))
            if not st.get("pole"):
                lay, glow = self._cap[key]
            a = ease((t - s) / 0.25) * ease((e - t) / 0.25)
            sc, ga = 0.9 + 0.1 * ease((t - s) / 0.25), 0.0
            pop = st.get("pop")
            if pop is not None:
                q = (t - (pop - L)) / 0.45
                if 0 <= q < 1:
                    sc *= 1 + 0.16 * math.sin(math.pi * q) * (1 - 0.4 * q)
                ga = max(0.0, 1 - abs(t - (pop - L) - 0.25) / 0.9) if t >= pop - L else 0.0
            cw, ch = int(lay.width * sc), int(lay.height * sc)
            cx, cy = st.get("x", 930) - lay.width / 2 + 30, st.get("y", 270) + lay.height / 2 - 30
            for src, al in ((glow, ga * a), (lay, a)):
                if al <= 0.01: continue
                r = np.array(src.resize((cw, ch), Image.LANCZOS)); r[..., 3] = (r[..., 3] * al).astype(np.uint8)
                img.alpha_composite(Image.fromarray(r), (int(cx - cw / 2), int(cy - ch / 2)))
            if pop is not None and 0 <= t - (pop - L) < 0.9:              # small confetti burst out of the card
                u = (t - (pop - L)) / 0.9; cf = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(cf); rng = np.random.default_rng(7)
                cols = [(255, 153, 51), (255, 255, 255), (19, 136, 8), (255, 214, 120), (0, 0, 128)]
                for n in range(22):
                    ang = rng.uniform(math.pi * 0.95, math.pi * 2.05); sp = rng.uniform(90, 210)
                    px = cx + math.cos(ang) * sp * ease(u); py = cy + math.sin(ang) * sp * ease(u) + 140 * u * u
                    al = int(255 * (1 - u) ** 1.3); c = cols[n % len(cols)]; rr = rng.uniform(4, 7)
                    d.rectangle((px - rr, py - rr * 0.55, px + rr, py + rr * 0.55), fill=c + (al,))
                img.alpha_composite(cf)

    def frame(self, k):
        from PIL import Image
        t = k / FPS
        out = self.held_zoom(self.base(k), t)
        img = Image.fromarray(np.clip(out[..., ::-1], 0, 255).astype(np.uint8)).convert("RGBA")
        self.stickers(img, t)
        self.overlays(img, t)
        self.countdown(img, t)
        return np.array(img.convert("RGB"))[..., ::-1]


# ======================================================================================= sheet / render / splice
def safe_guides(tile):
    import cv2
    g = tile.copy().astype(np.float32); sx, sy = tile.shape[1] / W, tile.shape[0] / H
    t_, b_, l_, r_ = int(SAFE["top"] * sy), int((H - SAFE["bottom"]) * sy), int(SAFE["left"] * sx), int((W - SAFE["right"]) * sx)
    m = np.ones(tile.shape[:2], bool); m[t_:b_, l_:r_] = False
    g[m] = g[m] * 0.82 + np.array([40, 40, 200]) * 0.18
    cv2.rectangle(g, (l_, t_), (r_, b_), (60, 220, 255), 1)
    return g.astype(np.uint8)


def cmd_sheet(arg):
    import cv2
    c = load_cfg(); R = Reel(c)
    if arg:
        ts = [float(x) for x in arg.split(",")]
    else:
        ts = sorted(set([round((cp[0] + cp[1]) / 2 - c["lead"], 2) for cp in c["captions"]] +
                        [round(s["t0"] + 0.25, 2) for s in R.segs] + [round(s["t0"] - 0.02, 2) for s in R.segs[1:]] + [0.1, R.T - 0.1]))
    tiles = []
    for t in ts:
        t = min(max(t, 0), R.T - 1 / FPS)
        fr = R.frame(int(round(t * FPS)))
        tile = safe_guides(cv2.resize(fr, (270, 480), interpolation=cv2.INTER_AREA))
        cv2.putText(tile, f"{t:.2f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(tile)
    per = 8
    while len(tiles) % per: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite("sheet.jpg", np.vstack([np.hstack(tiles[i:i + per]) for i in range(0, len(tiles), per)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("sheet.jpg", len(ts), "frames")


def cmd_chunk(out, n0, n1):
    import cv2
    cv2.setNumThreads(1)
    R = Reel(load_cfg())
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-threads", "2", "-pix_fmt", "yuv420p", out],
                           stdin=subprocess.PIPE)
    for k in range(n0, min(n1, R.N)):
        enc.stdin.write(R.frame(k).astype(np.uint8).tobytes())
    enc.stdin.close(); enc.wait()


def parallel(jobs):
    me = os.path.abspath(__file__)
    def one(j):
        subprocess.run([sys.executable, me, "chunk", j[0], str(j[1]), str(j[2])], check=True)
    with ThreadPoolExecutor(min(len(jobs), int(os.environ.get("REEL_JOBS", len(jobs))))) as ex:   # REEL_JOBS caps CPU use
        list(ex.map(one, jobs))


def cmd_render(a=None, b=None):
    c = load_cfg(); N = int(round(total_dur(c) * FPS))
    os.makedirs("slices", exist_ok=True)
    if a is None:
        q = math.ceil(N / 4)
        jobs = [(f"slices/full_{i}.mp4", i * q, min(N, (i + 1) * q)) for i in range(4)]
        parallel(jobs)
        open("slices/list.txt", "w").write("".join(f"file 'full_{i}.mp4'\n" for i in range(4)))
        run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "slices/list.txt", "-c", "copy", "silent.mp4"])
        for i in range(4): os.remove(f"slices/full_{i}.mp4")
        print("silent.mp4", N, "frames")
        return
    n0, n1 = max(0, int(a * FPS)), min(N, int(math.ceil(b * FPS)))
    if not os.path.exists("silent.mp4"):
        sys.exit("no silent.mp4 yet: run a full `render` first")
    q = math.ceil((n1 - n0) / 4)
    jobs = [(f"slices/s_{n0 + i * q:05d}_{min(n1, n0 + (i + 1) * q):05d}.mp4", n0 + i * q, min(n1, n0 + (i + 1) * q))
            for i in range(4) if n0 + i * q < n1]
    parallel(jobs)
    splice([(j[1], j[2], j[0]) for j in jobs], N)


def splice(slices, N):
    def reader(p):
        return subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    os.replace("silent.mp4", "silent_prev.mp4")
    base = reader("silent_prev.mp4")
    enc = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                            "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-threads", "2", "-pix_fmt", "yuv420p", "silent.mp4"], stdin=subprocess.PIPE)
    cur, cr = None, None
    for k in range(N):
        fr = base.stdout.read(W * H * 3)
        sl = next((s for s in slices if s[0] <= k < s[1]), None)
        if sl is not None:
            if cur is not sl:
                if cr: cr.kill()
                cur, cr = sl, reader(sl[2])
            f2 = cr.stdout.read(W * H * 3)
            if len(f2) == W * H * 3: fr = f2
        if len(fr) == W * H * 3: enc.stdin.write(fr)
    base.kill()
    if cr: cr.kill()
    enc.stdin.close(); enc.wait()
    for s in slices: os.remove(s[2])
    print("silent.mp4 re-spliced:", [(s[0], s[1]) for s in slices], "(previous kept as silent_prev.mp4)")


# ======================================================================================= audio
SR = 48000
VOICE_EQ = ("highpass=f=75:p=2,equalizer=f=180:t=q:w=1.0:g=-1.5,equalizer=f=340:t=q:w=1.1:g=-3.5,"
            "equalizer=f=3600:t=q:w=0.9:g=3.5,highshelf=f=9500:g=2.5,deesser=i=0.35:m=0.5:f=0.5")


def dec(path, ss=None, dur=None, ch=1):
    cmd = ["ffmpeg", "-nostdin", "-v", "error"] + (["-ss", f"{ss:.4f}"] if ss is not None else []) + (["-t", f"{dur:.4f}"] if dur else []) + \
          ["-i", path, "-vn", "-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()
    return x.reshape(-1, ch) if ch > 1 else x


def db(x): return 10 ** (x / 20)


def cmd_mix():
    c = load_cfg(); au = c["audio"]; T = total_dur(c); N = int(round(T * SR)); L = c["lead"]
    parts = []                                                       # voice: decoded ONCE from the original phone file
    for a, b in c["pieces"]:
        want = int(round((b - a) * SR)); seg = dec(c["raw"], a, b - a); seg = np.pad(seg, (0, max(0, want - len(seg))))[:want]
        k = int(0.02 * SR); r = np.linspace(0, 1, k, dtype=np.float32); seg[:k] *= r; seg[-k:] *= r[::-1]; parts.append(seg)
    peq = au.get("piece_eq", {})                                     # per-piece tone match ("2": "equalizer=...") for takes filmed differently
    for i, f in peq.items():
        i = int(i); x = parts[i]
        y = np.frombuffer(run(["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", f,
                               "-f", "f32le", "-"], input=x.astype(np.float32).tobytes(), capture_output=True).stdout, np.float32)
        parts[i] = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    if au.get("piece_level_match"):                                  # same speech loudness in every piece (loud frames only)
        def lvl(x):
            fr = x[: len(x) // 2400 * 2400].reshape(-1, 2400); r = np.sqrt((fr ** 2).mean(1)); return np.sqrt(np.mean(r[r > np.percentile(r, 40)] ** 2))
        ref = lvl(parts[0]); parts = [p * min(4.0, ref / (lvl(p) + 1e-9)) for p in parts]
    v = np.concatenate(parts); v = np.pad(v, (0, max(0, N - len(v))))[:N]
    v = np.frombuffer(run(["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af",
                           au.get("voice_eq", VOICE_EQ), "-f", "f32le", "-"], input=v.astype(np.float32).tobytes(),
                          capture_output=True).stdout, np.float32)[:N]
    v = np.pad(v, (0, N - len(v)))
    mix = np.repeat(v[:, None], 2, 1) * db(au.get("voice_gain_db", 3.0))
    for s in au.get("sfx", []):                                      # sfx at WORD time, played `sfx_lead` early
        x = dec(s["file"], ch=2); x = x * db(s.get("db", -28)) / (np.abs(x).max() + 1e-9)
        fo = int(0.05 * SR); x[-fo:] *= np.linspace(1, 0, fo)[:, None]
        i = max(0, int((s["t"] - au.get("sfx_lead", L)) * SR)); j = min(N, i + len(x)); mix[i:j] += x[:j - i]
    mu = au.get("music")
    if mu:
        m = dec(mu["file"], mu.get("ss", 0.0), T + 0.1, ch=2)[:N]; m = np.pad(m, ((0, N - len(m)), (0, 0)))
        m *= db(mu.get("db", -27)) / (np.sqrt(np.mean(m[: int(min(T, 20) * SR)] ** 2)) + 1e-9)
        tt = np.arange(N) / SR
        env = np.convolve(np.abs(v), np.ones(int(0.05 * SR)) / (0.05 * SR), mode="same")
        speaking = (env > db(-38)).astype(np.float32)
        att, rel = int(0.03 * SR), int(0.35 * SR); duck = np.zeros(N, np.float32); g = 0.0
        for n in range(0, N, 240):
            tgt = speaking[n]; g += (tgt - g) * (240 / att if tgt > g else 240 / rel); g = min(max(g, 0), 1); duck[n:n + 240] = g
        sw0, sw1 = mu.get("swell", [1.5, 4.0])                       # louder for the first ~2 s, then eases DOWN slowly
        menv = (1 + (db(mu.get("swell_db", 4)) - 1) * np.clip(1 - (tt - sw0) / sw1, 0, 1)) * np.clip(tt / 0.1, 0, 1)
        fade = mu.get("fade_out", 1.0); menv *= np.clip((T - tt) / fade, 0, 1)
        m *= (menv * (1 - duck * (1 - db(mu.get("duck_db", -6)))))[:, None]
        mix += m
    mix.astype(np.float32).tofile("mix_raw.f32")
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "mix_raw.f32",
         "-af", au.get("limiter", "alimiter=limit=0.84:attack=1:release=40:level=disabled"), "-c:a", "pcm_s24le", "mix.wav"])
    os.remove("mix_raw.f32"); print("mix.wav", round(T, 2), "s")


# ======================================================================================= export / check
def cmd_export():
    c = load_cfg(); name = c.get("name", "reel")
    os.makedirs("../exports", exist_ok=True); out = f"../exports/{name}.mp4"
    pb = c.get("playbar")                                            # thin progress bar at the very top (export only, no re-render)
    if pb:
        T = total_dur(c); h = pb.get("h", 10); col = "0x%02x%02x%02x" % tuple(c.get("accent", [232, 40, 52]))
        fc = (f"color=c=white@0.28:s={W}x{h}:r={FPS},format=rgba[tr];color=c={col}:s={W}x{h}:r={FPS}[bar];"
              f"[0:v][tr]overlay=0:{pb.get('y', 0)}:shortest=1[v1];[v1][bar]overlay=x='-W+W*t/{T:.3f}':y={pb.get('y', 0)}:shortest=1[v]")
        vmap = ["-filter_complex", fc, "-map", "[v]"]
    else:
        vmap = ["-map", "0:v"]
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", "silent.mp4", "-i", "mix.wav"] + vmap + ["-map", "1:a",
         "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
         "-shortest", "-movflags", "+faststart", out])
    print(out); cmd_check(out)


def cmd_check(path=None):
    c = load_cfg(); path = path or f"../exports/{c.get('name', 'reel')}.mp4"; T = total_dur(c); ok = True
    for f in [x for x in ("silent.mp4", "mix.wav", path) if os.path.exists(x)]:
        d = float(probe(f, "format=duration")[0]); flag = abs(d - T) > 0.1; ok &= not flag
        print(f"{f:40s} {d:7.2f} s  (reel {T:.2f})" + ("   <-- MISMATCH" if flag else ""))
    if os.path.exists(path):
        w, h = probe(path, "stream=width,height", "v:0")[:2]; pf = probe(path, "stream=pix_fmt", "v:0")[0]
        print("video", w, "x", h, pf, "" if (w, h, pf) == ("1080", "1920", "yuv420p") else "  <-- must be 1080x1920 yuv420p")
        r = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
        tail = r[r.rfind("Summary:"):]
        I = [l for l in tail.splitlines() if l.strip().startswith(("I:", "Peak:"))]
        print("loudness", " | ".join(x.strip() for x in I))
    caps = sorted([cp[:3] for cp in c["captions"]])
    for (s1, e1, a), (s2, e2, b) in zip(caps, caps[1:]):
        if s2 < e1 - 0.01: print("caption overlap:", a, "/", b); ok = False
    for s, e, txt in caps:
        if e - s < 0.6: print("caption shorter than 0.6 s:", txt)
    lay = sorted(c["layout"], key=lambda s: s["t"])
    if lay[0]["mode"] != "split": print("note: reel does not open in split view (default is split)")
    if not any(s["mode"] == "panel" for s in lay) and not c.get("no_anim_ok"): print("note: no full-screen animation segment (4-7 s rule)")
    print("CHECK", "OK" if ok else "FAILED")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd == "init": cmd_init()
    elif cmd == "workcopy": cmd_workcopy()
    elif cmd == "transcribe": cmd_transcribe(rest)
    elif cmd == "eyes": cmd_eyes()
    elif cmd == "roughcut": cmd_roughcut()
    elif cmd == "masks": cmd_masks()
    elif cmd == "sheet": cmd_sheet(rest[0] if rest else None)
    elif cmd == "chunk": cmd_chunk(rest[0], int(rest[1]), int(rest[2]))
    elif cmd == "render": cmd_render(*(map(float, rest[:2])) if len(rest) >= 2 else ())
    elif cmd == "mix": cmd_mix()
    elif cmd == "export": cmd_export()
    elif cmd == "check": cmd_check(rest[0] if rest else None)
    else: sys.exit(__doc__)
