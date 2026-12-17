"""Final-export checks for every reel (run on the file you will upload):
    python finalcheck.py <final.mp4> [voice_t0 voice_t1] [--speed 1.16] [--events name:t:dur,...]

1. Format: 1080x1920, yuv420p, video/audio durations match.
2. Loudness: integrated LUFS (target about -14), TRUE PEAK must be <= -1.0 dBTP.
3. Mono safety: mean stereo phase (aphasemeter) should be > 0.3.
4. Phone speakers: every event's level relative to the voice, full range vs a phone-speaker simulation
   (350 Hz - 8 kHz). Anything that drops more than ~3 dB on phone needs mid-range EQ (bass-only sounds vanish).
5. YouTube Shorts safe zones: frames every ~1.5 s with the UI zones tinted red
   (top 0-160, bottom 1500-1920, right 940-1080 from y 780-1500) -> <final>_safe.jpg. Look at it.
Times in --events and the voice window are in ORIGINAL (pre-speed) reel seconds; --speed maps them.
"""
import subprocess, sys, json
import numpy as np


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    a = sys.argv[1:]
    f = a[0]; speed = 1.0; events = []; vw = (None, None)
    rest = a[1:]
    if "--speed" in rest:
        i = rest.index("--speed"); speed = float(rest[i + 1]); del rest[i:i + 2]
    if "--events" in rest:
        i = rest.index("--events")
        for e in rest[i + 1].split(","):
            n, t, d = e.split(":"); events.append((n, float(t), float(d)))
        del rest[i:i + 2]
    if len(rest) >= 2: vw = (float(rest[0]), float(rest[1]))
    ok = True
    p = json.loads(sh(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,pix_fmt,duration", "-of", "json", f]).stdout)
    v = [s for s in p["streams"] if s["codec_type"] == "video"][0]; au = [s for s in p["streams"] if s["codec_type"] == "audio"][0]
    fmt_ok = v["width"] == 1080 and v["height"] == 1920 and v["pix_fmt"] == "yuv420p" and abs(float(v["duration"]) - float(au["duration"])) < 0.1
    print(f"[{'OK' if fmt_ok else 'FAIL'}] format {v['width']}x{v['height']} {v['pix_fmt']}  video {float(v['duration']):.2f}s audio {float(au['duration']):.2f}s")
    ok &= fmt_ok
    e = sh(["ffmpeg", "-nostdin", "-i", f, "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr.splitlines()
    I = float([l for l in e if l.strip().startswith("I:")][-1].split()[1]); TP = float([l for l in e if l.strip().startswith("Peak:")][-1].split()[1])
    lo_ok = -16 <= I <= -12.5 and TP <= -1.0
    print(f"[{'OK' if lo_ok else 'FAIL'}] loudness {I} LUFS, true peak {TP} dBTP (want about -14 LUFS, <= -1.0 dBTP)")
    ok &= lo_ok
    ph = [float(l.split("=")[1]) for l in sh(["ffmpeg", "-nostdin", "-i", f, "-af", "aphasemeter=video=0,ametadata=print:file=-", "-f", "null", "-"]).stdout.splitlines() if "phase" in l]
    mp = float(np.mean(ph)) if ph else 1.0
    print(f"[{'OK' if mp > 0.3 else 'FAIL'}] mono safety: mean phase {mp:.2f}")
    ok &= mp > 0.3

    def load(af):
        return np.frombuffer(subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", f, "-af", af, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                                            capture_output=True).stdout, np.float32)
    if vw[0] is not None:
        full = load("anull"); phone = load("highpass=f=350:p=2,highpass=f=350:p=2,lowpass=f=8000")
        S = 1 / speed
        def r(x, t0, t1):
            y = x[int(t0 * S * 48000):int(t1 * S * 48000)]; return 20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)
        vf, vp = r(full, *vw), r(phone, *vw)
        print("event levels vs voice:   full | phone   (drop on phone)")
        for n, t, d in events:
            a1, b1 = r(full, t, t + d) - vf, r(phone, t, t + d) - vp
            flag = "LOW ON PHONE" if a1 - b1 > 3 else ""
            print(f"  {n:14s} {a1:+5.1f} | {b1:+5.1f}  {flag}")
    import cv2
    W, H = 1080, 1920; dur = float(v["duration"]); tiles = []
    for t in np.arange(0.5, dur - 0.2, 1.5):
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", f, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        if len(raw) < W * H * 3: continue
        im = np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy(); ov = im.copy()
        cv2.rectangle(ov, (0, 0), (W, 160), (0, 0, 255), -1); cv2.rectangle(ov, (0, 1500), (W, H), (0, 0, 255), -1); cv2.rectangle(ov, (940, 780), (W, 1500), (0, 0, 255), -1)
        im = cv2.resize(cv2.addWeighted(ov, 0.35, im, 0.65, 0), (216, 384)); cv2.putText(im, f"{t:.1f}", (5, 22), 0, 0.6, (0, 255, 255), 2); tiles.append(im)
    per = 10
    while len(tiles) % per: tiles.append(np.zeros_like(tiles[0]))
    out = f.rsplit(".", 1)[0] + "_safe.jpg"
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + per]) for i in range(0, len(tiles), per)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("safe-zone sheet ->", out, "(look at it: no caption/label/CTA in the red zones)")
    print("ALL AUTO CHECKS OK" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
