"""Hook preview: anim/fx frames + draft captions + his voice + whooshes -> hook_preview.mp4 (work/)."""
import subprocess, numpy as np, cv2, fx

N = int(round(fx.END * fx.FPS))
WH = [(0.40, -15), (5.50, -18), (7.05, -15), (10.90, -15)]   # speed ramp, he appears, into the jacket, out of the cells
inputs = ["-ss", "0", "-t", f"{fx.END:.3f}", "-i", "cut.mp4"]
filt = ["[1:a]atrim=0:%.3f,asetpts=PTS-STARTPTS[v0]" % fx.END]
for i, (t, db) in enumerate(WH):
    inputs += ["-i", "sfx/whoosh_soft.wav"]
    filt.append(f"[{i + 2}:a]volume={db}dB,adelay={int(t * 1000)}|{int(t * 1000)}[w{i}]")
filt.append("[v0]" + "".join(f"[w{i}]" for i in range(len(WH))) + f"amix=inputs={len(WH) + 1}:normalize=0:duration=first[a]")
cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{fx.W}x{fx.H}", "-r", str(fx.FPS), "-i", "-"] + inputs + \
      ["-filter_complex", ";".join(filt), "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-crf", "17", "-preset", "medium",
       "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "hook_preview.mp4"]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for n in range(N):
    img = cv2.imread(f"anim/fx/{n:05d}.jpg")
    p.stdin.write(fx.draw_caption(img, n / fx.FPS).tobytes())
p.stdin.close(); p.wait()
# contact sheet of the finished video, 4 frames a second
fr = [cv2.resize(cv2.imread(f"anim/fx/{n:05d}.jpg"), (180, 320)) for n in range(0, N, 8)]
for i, im in enumerate(fr): cv2.putText(im, f"{i * 8 / fx.FPS:.2f}", (5, 20), 0, 0.55, (0, 255, 255), 2)
while len(fr) % 11: fr.append(np.zeros_like(fr[0]))
cv2.imwrite("hook_frames.jpg", np.vstack([np.hstack(fr[i:i + 11]) for i in range(0, len(fr), 11)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("hook_preview.mp4", N, "frames")
