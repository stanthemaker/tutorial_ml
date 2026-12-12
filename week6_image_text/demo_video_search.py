"""Week 6 demo - find a moment in a video by typing a sentence, with a ready-made CLIP.

    python demo_video_search.py                                # Tears of Steel: type sentences, blank line to stop
    python demo_video_search.py --query "a giant robot" --query "a couple arguing on a bridge"
    python demo_video_search.py --video my_walk.mp4            # your own video: any phone video works
    python demo_video_search.py --every 0.5                    # look at a frame every 0.5 s instead of every 1 s

NO TRAINING, THREE STEPS (see pretrained_clip.py for what "encode" means)
-------------------------------------------------------------------------
  1. take one frame every second, and encode each once -> 512 numbers per frame,
     saved in checkpoints/ (a 12-minute film is 734 frames)
  2. encode the sentence -> 512 numbers
  3. score every frame against the sentence, and show the best moments plus a
     timeline of the score across the whole video
A video is just a folder of photos with a clock: this is demo_photo_search.py
with the frames as the photos.

Neighbouring frames of one shot look alike and score alike, so after picking
the best frame the next pick must be at least --gap seconds away. Otherwise the
six "best moments" would be six seconds of the same shot.

THE VIDEO
---------
Tears of Steel (2012), a 12-minute short film made by the Blender Foundation
and released under Creative Commons Attribution 3.0: free to use, with credit
"(CC) Blender Foundation | mango.blender.org". The first run downloads the
720p version (370 MB) into the repo's data/videos folder.

OUTPUT
------
  results/video_search/<video>_<sentence>.png   the best moments and the timeline
  checkpoints/video_<video>_<every>s.pt         the saved 512 numbers per frame (step 1)
"""

import argparse
import os
import time
import urllib.request

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from common import device_name
from pretrained_clip import ask, encode_images, encode_text, file_name, get_device, load_clip, open_file

HERE = os.path.dirname(os.path.abspath(__file__))
FILM_URL = "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov"
FILM = os.path.join(os.path.dirname(HERE), "data", "videos", "tears_of_steel_720p.mov")
CREDIT = "Tears of Steel (CC) Blender Foundation | mango.blender.org"
OUT = os.path.join(HERE, "results", "video_search")
BATCH = 64


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def frames(video, every):
    """(seconds, PIL picture) for one frame every `every` seconds, read straight through.
    grab() moves to the next frame; retrieve() turns it into a picture only when we keep it."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    i, next_time = 0, 0.0
    while cap.grab():
        t = i / fps
        if t >= next_time:
            ok, bgr = cap.retrieve()
            if ok:
                yield t, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))   # OpenCV gives BGR
            next_time += every
        i += 1
    cap.release()


def frame_at(video, seconds):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, bgr = cap.read()
    cap.release()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_video(video, every, model, processor, device):
    """Steps 1: 512 numbers per frame, loaded from checkpoints/ if this video was done before."""
    name = file_name(os.path.splitext(os.path.basename(video))[0])
    cache = os.path.join(HERE, "checkpoints", f"video_{name}_{every:g}s.pt")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(video):
        saved = torch.load(cache)
        print(f"loaded the saved numbers for {len(saved['times']):,} frames from {cache}")
        return saved["times"], saved["embeddings"]

    print(f"encoding one frame every {every:g} s (only the first time) on {device} ...")
    start, times, rows, batch = time.time(), [], [], []
    for t, picture in frames(video, every):
        times.append(t)
        batch.append(picture)
        if len(batch) == BATCH:
            rows.append(encode_images(model, processor, batch, device))
            batch = []
            print(f"   {clock(t)} done   {time.time() - start:.0f} s")
    if batch:
        rows.append(encode_images(model, processor, batch, device))
    seconds = time.time() - start
    embeddings = torch.cat(rows)                                              # (frames, 512)
    print(f"encoded {len(times):,} frames ({clock(times[-1])} of video) in {seconds:.1f} s")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save({"times": times, "embeddings": embeddings, "seconds": seconds, "device": device_name(device)}, cache)
    return times, embeddings


def best_moments(scores, times, n, gap):
    """The n best frames, each at least `gap` seconds from every one picked before it."""
    picked = []
    for i in scores.argsort(descending=True).tolist():
        if all(abs(times[i] - times[j]) >= gap for j in picked):
            picked.append(i)
            if len(picked) == n:
                break
    return picked


def show_moments(video, times, scores, picked, title, path, credit):
    pictures = [frame_at(video, times[i]) for i in picked]
    h, w = pictures[0].shape[:2]
    row = 16 / 3 * h / w                                     # inches per row of frames, for this video's shape
    fig = plt.figure(figsize=(16, 2 * row + 3.2))
    grid = fig.add_gridspec(3, 3, height_ratios=[row, row, 2.2], hspace=0.25, wspace=0.05)
    for rank, (i, picture) in enumerate(zip(picked, pictures), 1):
        ax = fig.add_subplot(grid[(rank - 1) // 3, (rank - 1) % 3])
        ax.imshow(picture)
        ax.set_title(f"#{rank}   at {clock(times[i])}   score {scores[i]:.3f}", fontsize=11)
        ax.axis("off")
    line = fig.add_subplot(grid[2, :])
    line.plot(times, scores.numpy(), lw=0.8, color="tab:blue")
    for rank, i in enumerate(picked, 1):
        line.plot(times[i], scores[i], "o", color="tab:red")
        line.annotate(f"#{rank}", (times[i], scores[i]), textcoords="offset points", xytext=(0, 6),
                      ha="center", fontsize=9, color="tab:red")
    ticks = list(range(0, int(times[-1]) + 1, 60))
    line.set_xticks(ticks, [clock(t) for t in ticks])
    line.set_xlim(0, times[-1])
    line.set_xlabel("time in the video")
    line.set_ylabel("score")
    fig.suptitle(title, fontsize=15)
    if credit:
        fig.text(0.99, 0.01, credit, ha="right", fontsize=8, color="gray")
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default=None, help="any video file (default: Tears of Steel, downloaded if missing)")
    p.add_argument("--query", action="append", default=[], help="a sentence to search for (repeatable)")
    p.add_argument("--every", type=float, default=1.0, help="seconds between the frames we look at")
    p.add_argument("--top", type=int, default=6, help="how many moments to show (at most 6)")
    p.add_argument("--gap", type=float, default=5.0, help="seconds between two moments shown")
    args = p.parse_args()

    video = args.video or FILM
    if args.video is None and not os.path.exists(FILM):
        os.makedirs(os.path.dirname(FILM), exist_ok=True)
        print(f"downloading {FILM_URL} (370 MB) ...")
        urllib.request.urlretrieve(FILM_URL, FILM)
    device = get_device()
    model, processor = load_clip(device)
    times, embeddings = encode_video(video, args.every, model, processor, device)
    os.makedirs(OUT, exist_ok=True)
    stem = file_name(os.path.splitext(os.path.basename(video))[0])

    typed = not args.query
    for sentence in ask(args.query, "\nfind the moment (blank line to stop): "):
        scores = (encode_text(model, processor, [sentence], device) @ embeddings.T)[0]   # (frames,)
        picked = best_moments(scores, times, min(args.top, 6), args.gap)
        path = os.path.join(OUT, f"{stem}_{file_name(sentence)}.png")
        show_moments(video, times, scores, picked, f'"{sentence}"', path, CREDIT if args.video is None else "")
        print(f'"{sentence}": ' + ", ".join(f"{clock(times[i])} ({scores[i]:.3f})" for i in picked) + f"  -> {path}")
        if typed:
            open_file(path)


if __name__ == "__main__":
    main()
