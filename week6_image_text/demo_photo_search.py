"""Week 6 demo - search photos by typing a sentence, with a ready-made CLIP.

    python demo_photo_search.py                                   # COCO's 5,000 photos: type sentences, blank line to stop
    python demo_photo_search.py --query "a dog sleeping on a sofa" --query "a red double-decker bus"
    python demo_photo_search.py --like ../data/coco/val2017/000000039769.jpg   # photos that look like this one
    python demo_photo_search.py --folder "C:/Users/me/Pictures"   # your own photos instead (subfolders too)
    python demo_photo_search.py --benchmark                       # COCO only: how often is the right photo first?

NO TRAINING, THREE STEPS (see pretrained_clip.py for what "encode" means)
-------------------------------------------------------------------------
  1. encode every photo once  -> 512 numbers each, saved in checkpoints/
  2. encode the sentence      -> 512 numbers
  3. score every photo: the sentence's 512 numbers . the photo's 512 numbers.
     Show the 8 highest.
Step 1 is the slow one, and it only runs the first time: after that the saved
numbers are loaded, and a search is one (1 x 512) @ (512 x 5,000) multiply.

THE PHOTOS
----------
COCO 2017 validation set: 5,000 everyday photos (people, animals, streets,
kitchens, sports), each with 5 captions written by people. The first run
downloads it (1 GB) into the repo's data/coco folder. CLIP never trained on
these captions; --benchmark uses them to grade the search: for each of the
25,014 captions, is its own photo first among the 5,000?

OUTPUT
------
  results/photo_search/<sentence>.png        the 8 best photos, with their scores
  checkpoints/photos_<folder>_<id>.pt        the saved 512 numbers per photo (step 1)
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from common import device_name
from pretrained_clip import ask, encode_images, encode_text, file_name, get_device, load_clip, open_file

HERE = os.path.dirname(os.path.abspath(__file__))
COCO = os.path.join(os.path.dirname(HERE), "data", "coco")
COCO_PHOTOS = os.path.join(COCO, "val2017")
COCO_CAPTIONS = os.path.join(COCO, "annotations", "captions_val2017.json")
OUT = os.path.join(HERE, "results", "photo_search")
PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
BATCH = 64


def download_coco():
    """The 5,000 photos (815 MB) and their captions (in a 253 MB zip of annotations)."""
    os.makedirs(COCO, exist_ok=True)
    for url, wanted in (("http://images.cocodataset.org/zips/val2017.zip", COCO_PHOTOS),
                        ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", COCO_CAPTIONS)):
        if os.path.exists(wanted):
            continue
        zip_path = os.path.join(COCO, os.path.basename(url))
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            names = [n for n in z.namelist() if n.startswith("val2017/") or n == "annotations/captions_val2017.json"]
            z.extractall(COCO, members=names)
        os.remove(zip_path)


def find_photos(folder):
    """Every photo under folder (subfolders included), as paths relative to it, sorted."""
    found = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(PHOTO_TYPES):
                found.append(os.path.relpath(os.path.join(root, f), folder))
    return sorted(found)


def encode_folder(folder, model, processor, device):
    """Step 1: 512 numbers for every photo, loaded from checkpoints/ if this folder was done before."""
    files = find_photos(folder)
    if not files:
        raise SystemExit(f"no photos ({', '.join(PHOTO_TYPES)}) found in {folder}")
    where = hashlib.md5(os.path.abspath(folder).encode()).hexdigest()[:8]   # two folders with one name stay apart
    cache = os.path.join(HERE, "checkpoints", f"photos_{file_name(os.path.basename(os.path.abspath(folder)))}_{where}.pt")
    if os.path.exists(cache):
        saved = torch.load(cache)
        if saved["files"] == files:
            print(f"loaded the saved numbers for {len(files):,} photos from {cache}")
            return saved["files"], saved["embeddings"]

    print(f"encoding {len(files):,} photos (only the first time) on {device} ...")
    start, keep, rows = time.time(), [], []
    for i in range(0, len(files), BATCH):
        pictures, names = [], []
        for f in files[i:i + BATCH]:
            try:
                pictures.append(Image.open(os.path.join(folder, f)).convert("RGB"))
                names.append(f)
            except OSError:
                print(f"   skipped {f}: not a readable picture")
        if pictures:
            rows.append(encode_images(model, processor, pictures, device))
            keep += names
        done = min(i + BATCH, len(files))
        if done % (BATCH * 10) == 0 or done == len(files):
            print(f"   {done:,} / {len(files):,}   {time.time() - start:.0f} s")
    seconds = time.time() - start
    embeddings = torch.cat(rows)                                          # (n, 512)
    print(f"encoded {len(keep):,} photos in {seconds:.1f} s ({len(keep) / seconds:.0f} photos per second)")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save({"files": keep, "embeddings": embeddings, "seconds": seconds, "device": device_name(device)}, cache)
    return keep, embeddings


def show_best(folder, files, scores, title, path, n=8):
    """The n highest-scoring photos in a 2 x 4 grid, saved to path."""
    best = scores.topk(min(n, len(files)))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for rank, (ax, score, i) in enumerate(zip(axes.flat, best.values.tolist(), best.indices.tolist()), 1):
        ax.imshow(Image.open(os.path.join(folder, files[i])).convert("RGB"))
        ax.set_title(f"#{rank}   score {score:.3f}\n{files[i]}", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(best.values):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


@torch.no_grad()
def benchmark(files, embeddings, model, processor, device):
    """COCO's own captions as the test: for each caption, where does its photo rank among the 5,000?"""
    with open(COCO_CAPTIONS) as f:
        coco = json.load(f)
    row_of = {os.path.basename(f): r for r, f in enumerate(files)}
    photo_of_id = {im["id"]: row_of[im["file_name"]] for im in coco["images"]}
    captions = [a["caption"].strip() for a in coco["annotations"]]
    owner = torch.tensor([photo_of_id[a["image_id"]] for a in coco["annotations"]])   # caption -> its photo's row

    start = time.time()
    text = torch.cat([encode_text(model, processor, captions[i:i + 512], device)
                      for i in range(0, len(captions), 512)])                   # (25014, 512)
    print(f"encoded {len(captions):,} captions in {time.time() - start:.1f} s")
    scores = text @ embeddings.T                                                # (25014, 5000)

    # sentence -> photo: how many photos score above the right one?
    right = scores[torch.arange(len(captions)), owner]
    rank = (scores > right[:, None]).sum(dim=1)                                 # 0 = first
    # photo -> sentence: is one of its own 5 captions among its best k?
    top = scores.T.topk(10, dim=1).indices                                      # (5000, 10) caption rows
    mine = owner[top] == torch.arange(len(files))[:, None]                      # (5000, 10) True = its own caption

    grades = {"photos": len(files), "captions": len(captions),
              "sentence_to_photo": {k: (rank < k).float().mean().item() for k in (1, 5, 10)},
              "photo_to_sentence": {k: mine[:, :k].any(dim=1).float().mean().item() for k in (1, 5, 10)}}
    print(f"\nCOCO val2017: {len(files):,} photos, {len(captions):,} captions, CLIP ViT-B/32, no training")
    print("                      first     top 5    top 10")
    for name, key in (("sentence -> photo", "sentence_to_photo"), ("photo -> sentence", "photo_to_sentence")):
        print(f"  {name} " + "".join(f"{100 * grades[key][k]:8.1f}%" for k in (1, 5, 10)))
    print(f"  (a random guess puts the right photo first {100 / len(files):.2f}% of the time)")
    with open(os.path.join(OUT, "benchmark.json"), "w") as f:
        json.dump(grades, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", default=None, help="a folder of photos (default: COCO val2017, downloaded if missing)")
    p.add_argument("--query", action="append", default=[], help="a sentence to search for (repeatable)")
    p.add_argument("--like", default=None, help="a photo: find the photos that look most like it")
    p.add_argument("--benchmark", action="store_true", help="grade the search with COCO's captions")
    args = p.parse_args()

    if args.folder is None:
        download_coco()
    folder = args.folder or COCO_PHOTOS
    device = get_device()
    model, processor = load_clip(device)
    files, embeddings = encode_folder(folder, model, processor, device)
    os.makedirs(OUT, exist_ok=True)

    if args.benchmark:
        if args.folder is not None:
            raise SystemExit("--benchmark needs COCO's captions, so it only works without --folder")
        benchmark(files, embeddings, model, processor, device)
        return

    if args.like:
        like = encode_images(model, processor, [Image.open(args.like).convert("RGB")], device)   # (1, 512)
        path = os.path.join(OUT, f"like_{file_name(os.path.basename(args.like))}.png")
        show_best(folder, files, (like @ embeddings.T)[0], f"photos like {os.path.basename(args.like)}", path)
        print(f"saved {path}")
        return

    typed = not args.query
    for sentence in ask(args.query, "\nsearch for (blank line to stop): "):
        start = time.time()
        scores = (encode_text(model, processor, [sentence], device) @ embeddings.T)[0]   # (n,)
        seconds = time.time() - start
        path = os.path.join(OUT, f"{file_name(sentence)}.png")
        show_best(folder, files, scores, f'"{sentence}"', path)
        print(f'"{sentence}": searched {len(files):,} photos in {1000 * seconds:.0f} ms -> {path}')
        if typed:
            open_file(path)


if __name__ == "__main__":
    main()
