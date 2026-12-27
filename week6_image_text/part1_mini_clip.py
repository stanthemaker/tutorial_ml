"""Week 6 Part 1 - Mini-CLIP: one space for pictures and sentences.

    python part1_mini_clip.py --check                        # test the code in seconds: no data, no training
    python part1_mini_clip.py                                # train with hard negatives (WORD ORDER), then grade
    python part1_mini_clip.py --no-hard-negatives            # the same without them: the plain CLIP loss
    python part1_mini_clip.py --eval [--no-hard-negatives]   # grade the saved checkpoint, no training
    trackio show --project week6-image-text

THE IDEA
--------
Two networks. One turns a picture into 64 numbers, the other turns a caption
into 64 numbers. Train them together so that a picture and its own caption land
in the same place, and a picture and someone else's caption land far apart.
Nothing else: no labels, no classes, no classifier head. Just pairs.

Once trained, the 64 numbers are a shared language. To find "a red 7 left of a
blue 2" among 10,000 pictures, encode the sentence once and pick the picture
closest to it. To classify an MNIST digit without ever training a classifier,
encode "a white 0", ..., "a white 9" and pick the closest of the ten.

THE MODEL: two encoders, one space
----------------------------------
    image  3 x 64 x 64                          caption  "a red 7 left of a blue 2"
    patchify Conv(8x8, stride 8)   64 x 128     tokenize               9 numbers
    [CLS] + 64 patches             65 x 128     word table              9 x 128
    + position table               65 x 128     + position table        9 x 128
    4 x Block                      65 x 128     4 x Block, pads masked  9 x 128
    LN, keep token 0 ([CLS])           128      LN, keep token 0 ([CLS])    128
    Linear(128 -> 64)                   64      Linear(128 -> 64)            64
    divide by its length                64      divide by its length         64
                                 |                          |
                                 '---- similarity = dot product ----'

The image side is week 5's transformer reading patches (a "ViT", vision
transformer); the text side is the same blocks reading words. A Block is week 5's
block without e: LN -> attention -> + -> LN -> MLP -> +. [CLS] is one extra token
with no picture or word of its own; attention lets it read from all the others,
so its output is the summary we keep.

Both outputs are divided by their length, so every point lies on a sphere, and
the dot product of two of them is the cosine of the angle between them: 1 = same
direction, 0 = unrelated, -1 = opposite.

THE LOSS
--------
A batch of B pictures and their B captions gives a B x B table of similarities:

                 caption 0   caption 1   caption 2  ...
    picture 0     [0.91]       0.12        -0.30         row 0: which caption is picture 0's?
    picture 1      0.05       [0.87]        0.22         the right answer is on the diagonal
    picture 2     -0.11        0.31        [0.79]

Each row is a B-way classification ("which of these captions is mine?") whose
right answer is the diagonal, so it is the same cross-entropy loss as week 2,
with the batch's own captions as the classes. Each column is the same question
the other way round ("which picture is mine?"). The loss is the average of the
two. The similarities are multiplied by 1 / temperature first: cosines only go
from -1 to 1, too narrow a range for a confident softmax. CLIP learns the
temperature, and so do we.

WORD ORDER: THE BAG-OF-WORDS PROBLEM
------------------------------------
"a red 7 left of a blue 2" and "a blue 2 left of a red 7" use exactly the same
words, but describe different pictures. The grading at the end tests this: for
every two-digit test picture, does the model score its true caption above the
same words in another order? A model that only notices which words appear
scores 50%.

The loss only teaches what the batch makes the model tell apart. In a batch of
256 random captions there is almost never one with the same words as yours in
another order, so nothing rewards reading the order, and a model trained on
random batches alone does not learn it. Real CLIP has the same weakness.

Hard negatives put those captions in the batch on purpose: for every two-digit
caption, two shuffled copies (colours swapped, digits swapped) are added as
extra wrong answers (see clip_loss). They are on by default; everything else is
the same with --no-hard-negatives, which trains on random batches alone.

One detail that matters: the word table starts as small as the position table
(std 0.02, as in CLIP). nn.Embedding's default is std 1.0, 50 times larger; then
"which word" drowns out "where", and the model stays a bag of words even with
hard negatives.

OUTPUT
------
  checkpoints/part1_clip_hard.pt              overwritten after every epoch (part1_clip.pt with --no-hard-negatives)
  results/part1_clip_hard/train_log.json      per-epoch loss, accuracy, seconds
  results/part1_clip_hard/eval.json           the grades printed at the end
  results/part1_clip_hard/similarity_XX.png   the table above, for 8 test pictures, after epoch XX
"""

import argparse
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (CANVAS, MAX_LEN, PAD, VOCAB, Scenes, all_captions, count_params, device_name,
                    get_device, mentions_held_out, mnist_test_centred, results_dir, shuffled_captions,
                    split_caption, test_scenes, tokenize, weights_path)

NAME = "part1_clip"


# ------------------------------------------------------------------ the model

class Block(nn.Module):
    """Week 5's transformer block with e taken out:

        h -> LN -> attention -> + -> LN -> MLP -> +
        '-------------------------'  '------------'   residual: the input is added back

    Without e, each LayerNorm learns its own fixed scale and shift (week 5 had
    elementwise_affine=False because e supplied them).
    """

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        # first half: LN -> attention -> +
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)                    # W_Q, W_K, W_V side by side
        self.proj = nn.Linear(dim, dim)                       # mixes the heads' outputs
        # second half: LN -> MLP -> +
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def attention(self, h, keep=None):
        """softmax(Q K^T / sqrt(d)) V, run by 4 heads side by side, exactly as in week 5.
        New: keep (B x N, True = a real token). A <pad> is not a word, so no token
        may read from it: its column of the attention table is switched off.
        Shapes for the image side: (B, 65, 128); for the text side: (B, 9, 128)."""
        B, N, D = h.shape
        # TODO: review how to get q k v 
        q , k , v = []
        # 
        # 
        mask = None if keep is None else keep[:, None, None, :]   # (B, 1, 1, N): the same for every head and row
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)   # (B, 4, N, 32)
        out = out.transpose(1, 2).reshape(B, N, D)            # the 4 heads side by side again: (B, N, 128)
        return self.proj(out)

    def forward(self, h, keep=None):
        a = self.norm1(h)                # LN
        a = self.attention(a, keep)      # attention
        h = h + a                        # +
        m = self.norm2(h)                # LN
        m = self.mlp(m)                  # MLP: 128 -> 512 -> 128, each token on its own
        h = h + m                        # +
        return h


class ImageEncoder(nn.Module):
    """A picture -> 64 numbers. See the diagram at the top (left column)."""

    def __init__(self, dim=128, depth=4, heads=4, patch=8, out_dim=64):
        super().__init__()
        n = (CANVAS // patch) ** 2                                       # 64 patches
        self.patchify = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))                  # the [CLS] token
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)       # where each patch is
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, out_dim)

    def forward(self, x):
        # TODO
        h = self.patchify(x)                                 # (B, 128, 8, 8)
        # h = h.flatten(_).transpose(_, _)                   # (B, 64, 128): 64 tokens
        cls = self.cls.expand(len(x), -1, -1)                # cls hsa the shape of (B, 1, 128)
        # h = concat h with cls ?                  # (B, 65, 128): [CLS] first
        # h = add h with position table ?                                 # + position table
        for block in self.blocks:
            h = block(h)                                     # (B, 65, 128)
        h = self.norm(h[:, 0])                               # LN, keep [CLS]: (B, 128)
        return self.out(h)                                   # (B, 64)


class TextEncoder(nn.Module):
    """A caption (as word numbers from tokenize) -> 64 numbers. Right column of the diagram."""

    def __init__(self, dim=128, depth=4, heads=4, out_dim=64, word_std=0.02):
        super().__init__()
        ## TODO: explain what's nn.Embedding doing ?
        self.words = nn.Embedding(len(VOCAB), dim)                       # one row per word
        nn.init.normal_(self.words.weight, std=word_std)                 # as small as the position table (CLIP's init)
        self.pos = nn.Parameter(torch.randn(1, MAX_LEN, dim) * 0.02)     # first word, second word, ...
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, out_dim)

    def forward(self, ids):
        keep = ids != PAD                                    # (B, 9): True = a real word
        h = self.words(ids)                                  # (B, 9, 128)
        h = h + self.pos                                     # + position table
        for block in self.blocks:
            h = block(h, keep)                               # (B, 9, 128)
        h = self.norm(h[:, 0])                               # LN, keep [CLS] (always first): (B, 128)
        return self.out(h)                                   # (B, 64)


class MiniCLIP(nn.Module):
    def __init__(self, dim=128, depth=4, heads=4, patch=8, out_dim=64, word_std=0.02):
        super().__init__()
        self.image_encoder = ImageEncoder(dim, depth, heads, patch, out_dim)
        self.text_encoder = TextEncoder(dim, depth, heads, out_dim, word_std)
        # 1 / temperature, stored as its log so it stays positive. CLIP starts it at 1 / 0.07.
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_images(self, images):
        # TODO: normalization: look up F.normalize 
        img_token = self.image_encoder(images)
        return img_token        

    def encode_text(self, ids):
        txt_token = self.text_encoder(ids)
        return txt_token

    def scale(self):
        return self.log_scale.exp().clamp(max=100)                      # CLIP's cap: temperature >= 0.01


def clip_loss(img, txt, scale, negatives=None):
    """img, txt: (B, 64), row i of each from the same picture-caption pair.
    See THE LOSS at the top.

    negatives (M, 64), optional: extra captions that belong to no picture
    (hard negatives, on unless --no-hard-negatives). They become M extra columns, wrong for every picture.
    They join the rows' question only: a caption with no picture has no
    column question of its own to ask."""
    # TODO: calculate loss 
    # logits = scale * img inner product with txt            # (B, B): row i = picture i vs every caption, look up @ and .T operation 
    target = torch.arange(len(img), device=img.device)       # picture i's caption is caption i: the diagonal
    by_col = F.cross_entropy(logits.T, target)               # each caption: which picture?
    if negatives is not None:
        # extra_logits = scale * img inner product with negatives
        # logits = torch.cat([_, _], dim=_)           # (B, B + M): the right answer is still column i
        pass
    by_row = F.cross_entropy(logits, target)                 # each picture: which caption?
    return (by_row + by_col) / 2


# ------------------------------------------------------------------ grading

@torch.no_grad()
def embed_images(model, images, batch=1000):
    return torch.cat([model.encode_images(images[i:i + batch]) for i in range(0, len(images), batch)])


@torch.no_grad()
def embed_text(model, captions, device, batch=1000):
    return torch.cat([model.encode_text(tokenize(captions[i:i + batch]).to(device))
                      for i in range(0, len(captions), batch)])


@torch.no_grad()
def zero_shot_mnist(model, mnist, device):
    """The 10,000 MNIST test digits, each against "a white 0" ... "a white 9"."""
    images, labels = mnist
    prompts = embed_text(model, [f"a white {d}" for d in range(10)], device)    # (10, 64)
    guess = (embed_images(model, images) @ prompts.T).argmax(dim=1)             # (10000,)
    return (guess == labels).float().mean().item()


def similarity_figure(model, images, captions, device, path, title):
    """The B x B table from THE LOSS, for a few test pictures, as a picture."""
    with torch.no_grad():
        sims = (model.encode_images(images) @ embed_text(model, captions, device).T).cpu().numpy()
    n = len(captions)
    fig = plt.figure(figsize=(1.1 * n + 3.2, 1.1 * n + 1.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[2.6, n], height_ratios=[1, n], wspace=0.02, hspace=0.02)
    sub = grid[0, 1].subgridspec(1, n, wspace=0.05)
    for j in range(n):                                       # the pictures along the top
        top = fig.add_subplot(sub[0, j])
        top.imshow(images[j].permute(1, 2, 0).cpu().numpy())
        top.axis("off")
    ax = fig.add_subplot(grid[1, 1])
    ax.imshow(sims.T, cmap="viridis", vmin=-0.2, vmax=1.0)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{sims[j, i]:.2f}", ha="center", va="center", fontsize=8,
                    color="black" if sims[j, i] > 0.6 else "white")
    ax.set_xticks([])
    ax.set_yticks(range(n))
    ax.set_yticklabels(captions, fontsize=8)
    ax.yaxis.tick_left()
    fig.canvas.draw()                                        # so the pictures have their final positions
    y = max(a.get_window_extent().y1 for a in fig.axes[:n]) / fig.bbox.height
    fig.text(0.5, y + 0.01, title, ha="center", va="bottom", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return rgb


@torch.no_grad()
def word_order(model, images, canonical, device):
    """The bag-of-words test: for each two-digit picture, does its true caption score
    above the same words in another order (common.shuffled_captions)? 50% = cannot tell."""
    img = embed_images(model, images)
    grades = {}
    for kind, which in (("colours swapped", 0), ("digits swapped", 1)):
        rows, true, wrong = [], [], []
        for i, c in enumerate(canonical):
            if split_caption(c)[1] is None:
                continue
            other = shuffled_captions(c)[which]
            if other is not None:
                rows.append(i); true.append(c); wrong.append(other)
        rows = torch.tensor(rows, device=device)
        s_true = (img[rows] * embed_text(model, true, device)).sum(1)
        s_wrong = (img[rows] * embed_text(model, wrong, device)).sum(1)
        grades[kind] = {"accuracy": (s_true > s_wrong).float().mean().item(), "n": len(rows)}
    return grades


@torch.no_grad()
def evaluate(model, device, out):
    """Every grade for the slides. Prints a table and writes results/<name>/eval.json."""
    model.eval()
    grades = {"zero_shot_mnist": zero_shot_mnist(model, mnist_test_centred(device), device)}

    # Each test picture against every caption there can be: right = exactly its own.
    images, _, canonical = test_scenes(device)
    candidates = all_captions()
    guess = (embed_images(model, images) @ embed_text(model, candidates, device).T).argmax(dim=1)
    right = [candidates[g] == c for g, c in zip(guess.tolist(), canonical)]

    groups = {"one digit, seen pair": [], "one digit, held-out pair": [],
              "two digits, both seen": [], "two digits, one or two held out": []}
    for ok, c in zip(right, canonical):
        held = mentions_held_out(c)
        if split_caption(c)[1] is None:
            groups["one digit, held-out pair" if held else "one digit, seen pair"].append(ok)
        else:
            groups["two digits, one or two held out" if held else "two digits, both seen"].append(ok)
    grades["scenes"] = {k: {"accuracy": sum(v) / len(v), "n": len(v)} for k, v in groups.items()}

    grades.update(word_order(model, images, canonical, device))

    print(f"\nzero-shot MNIST: 10,000 test digits vs \"a white 0\" ... \"a white 9\"   "
          f"{100 * grades['zero_shot_mnist']:.2f}%")
    print(f"test pictures vs all {len(candidates):,} possible captions (right = exactly its own):")
    for k, v in grades["scenes"].items():
        print(f"    {k:34s} {100 * v['accuracy']:6.2f}%   ({v['n']:,} pictures)")
    print("bag-of-words test, two-digit pictures: true caption vs the same words in another order")
    for kind, example in (("colours swapped", "a blue 7 left of a red 2"),
                          ("digits swapped", "a blue 2 left of a red 7")):
        print(f"    {kind:16s} e.g. \"{example}\" for \"a red 7 left of a blue 2\"   "
              f"{100 * grades[kind]['accuracy']:6.2f}%   ({grades[kind]['n']:,})   50% = cannot tell")
    with open(os.path.join(out, "eval.json"), "w") as f:
        json.dump(grades, f, indent=1)
    return grades


# ------------------------------------------------------------------ training

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--dim", type=int, default=128, help="numbers per token")
    p.add_argument("--depth", type=int, default=4, help="blocks in each encoder")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--patch", type=int, default=8)
    p.add_argument("--out-dim", type=int, default=64, help="size of the shared space")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hard-negatives", action=argparse.BooleanOptionalAction, default=True,
                   help="add every two-digit caption with its words shuffled as an extra wrong answer "
                        "(on by default; --no-hard-negatives turns it off)")
    p.add_argument("--word-std", type=float, default=0.02,
                   help="spread of the word table at the start (nn.Embedding's own default is 1.0)")
    p.add_argument("--project", default="week6-image-text")
    p.add_argument("--name", default=None, help="checkpoint and results name "
                   "(default: part1_clip_hard, or part1_clip with --no-hard-negatives)")
    p.add_argument("--eval", action="store_true", help="grade the saved checkpoint, no training")
    p.add_argument("--check", action="store_true", help="test the code in seconds, no data")
    args = p.parse_args()
    args.name = args.name or (NAME + "_hard" if args.hard_negatives else NAME)
    return args


def build(c):
    return MiniCLIP(dim=c["dim"], depth=c["depth"], heads=c["heads"], patch=c["patch"], out_dim=c["out_dim"],
                    word_std=c.get("word_std", 0.02))


def train(model, args, device):
    import trackio

    out = results_dir(args.name)
    scenes = Scenes(device)
    mnist = mnist_test_centred(device)
    show_images, show_captions, _ = test_scenes(device, n=8, seed=1)     # the 8 for the figure
    order_images, _, order_canonical = test_scenes(device, n=2000, seed=2)   # word order, every epoch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    steps_per_epoch = 60_000 // args.batch_size              # one "epoch" = as many pictures as MNIST has digits
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                pct_start=0.05, anneal_strategy="cos")
    print(f"{args.name}  device {device}  parameters {count_params(model):,}  "
          f"steps/epoch {steps_per_epoch}  batch {args.batch_size}")

    log = {"epoch": [], "loss": [], "batch_accuracy": [], "zero_shot_mnist": [], "temperature": [],
           "colours_swapped": [], "digits_swapped": [],
           "seconds": [], "params": count_params(model), "device": device_name(device)}
    trackio.init(project=args.project, name=args.name, config={**vars(args), "params": count_params(model)})
    g = torch.Generator().manual_seed(args.seed)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total, hits = time.time(), 0.0, 0.0
        for _ in range(steps_per_epoch):
            images, captions, canonical = scenes.sample(args.batch_size, generator=g)
            ids = tokenize(captions).to(device)

            img = model.encode_images(images)                # (B, 64)
            txt = model.encode_text(ids)                     # (B, 64)
            neg = None
            if args.hard_negatives:                          # each two-digit caption, words shuffled (common.py)
                # Swapping colours can make a held-out pair ("a blue 2"). Leave those out: the
                # model must never see a held-out pair in training, not even as a wrong answer.
                shuffled = [s for c in captions if len(c.split()) > 3
                            for s in shuffled_captions(c) if s is not None and not mentions_held_out(s)]
                neg = model.encode_text(tokenize(shuffled).to(device))   # (M, 64), M is about B
            loss = clip_loss(img, txt, model.scale(), neg)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

            # batch accuracy: does each picture's closest caption in the batch mean the same
            # picture? (Two pictures can have the same caption, so compare meanings, not positions.)
            with torch.no_grad():
                pick = (img @ txt.T).argmax(dim=1).tolist()
                hits += sum(canonical[j] == canonical[i] for i, j in enumerate(pick)) / len(pick)
            total += loss.item()
            step += 1
            if step % 50 == 0:
                trackio.log({"loss": loss.item(), "temperature": 1 / model.scale().item()}, step=step)

        seconds = time.time() - start
        model.eval()
        zs = zero_shot_mnist(model, mnist, device)
        order = word_order(model, order_images, order_canonical, device)
        rgb = similarity_figure(model, show_images, show_captions, device,
                                os.path.join(out, f"similarity_{epoch:02d}.png"),
                                f"after epoch {epoch}: cosine similarity, picture (column) vs caption (row)")
        row = {"epoch": epoch, "loss": total / steps_per_epoch, "batch_accuracy": hits / steps_per_epoch,
               "zero_shot_mnist": zs, "temperature": 1 / model.scale().item(),
               "colours_swapped": order["colours swapped"]["accuracy"],
               "digits_swapped": order["digits swapped"]["accuracy"], "seconds": seconds}
        for k, v in row.items():
            log[k].append(v)
        trackio.log({**{f"epoch_{k}": v for k, v in row.items()},
                     "similarity": trackio.Image(rgb, caption=f"epoch {epoch}")}, step=step)
        torch.save({"model": model.state_dict(), "config": vars(args), "epoch": epoch}, weights_path(args.name))
        with open(os.path.join(out, "train_log.json"), "w") as f:
            json.dump(log, f, indent=1)
        print(f"epoch {epoch:3d}  loss {row['loss']:.4f}  batch acc {100 * row['batch_accuracy']:5.1f}%  "
              f"zero-shot MNIST {100 * zs:5.2f}%  word order {100 * row['digits_swapped']:5.1f}%  "
              f"temperature {row['temperature']:.4f}  {seconds:.1f}s")
    trackio.finish()
    print(f"saved {weights_path(args.name)}")


# ------------------------------------------------------------------ --check

def check():
    """python part1_mini_clip.py --check

    Tests the code in a few seconds on the CPU, on made-up numbers: no data, no training."""
    torch.manual_seed(0)
    ok_all = True

    def mark(ok, what):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"   {'ok   ' if ok else 'WRONG'}  {what}")

    B, N, D, heads = 2, 9, 128, 4
    block = Block(D, heads).eval()
    h = torch.randn(B, N, D)
    keep = torch.tensor([[True] * 4 + [False] * 5, [True] * 9])           # caption 0 has 4 tokens, then pads

    print("1. attention with a padding mask")
    reference = nn.MultiheadAttention(D, heads, batch_first=True).eval()   # PyTorch's own, given our weights
    with torch.no_grad():
        reference.in_proj_weight.copy_(block.qkv.weight); reference.in_proj_bias.copy_(block.qkv.bias)
        reference.out_proj.weight.copy_(block.proj.weight); reference.out_proj.bias.copy_(block.proj.bias)
        got = block.attention(h, keep)
        want = reference(h, h, h, key_padding_mask=~keep, need_weights=False)[0]
        mark(got.shape == (B, N, D), f"output {tuple(got.shape)}, should be {(B, N, D)}")
        mark(torch.allclose(got, want, atol=1e-5), "same numbers as nn.MultiheadAttention(key_padding_mask=...)")
        h2 = h.clone(); h2[0, 4:] = torch.randn(5, D) * 10                 # change only caption 0's pads
        mark(torch.allclose(block(h2, keep)[0, :4], block(h, keep)[0, :4], atol=1e-5),
             "changing the pads changes nothing at the real words")

    print("2. clip_loss")
    img, txt = F.normalize(torch.randn(5, 64), dim=-1), F.normalize(torch.randn(5, 64), dim=-1)
    scale = torch.tensor(10.0)
    S = scale * img @ txt.T
    by_hand = 0.0
    for i in range(5):                                       # one picture and one caption at a time
        by_hand += -torch.log(S[i].exp()[i] / S[i].exp().sum()) / 10
        by_hand += -torch.log(S[:, i].exp()[i] / S[:, i].exp().sum()) / 10
    mark(torch.allclose(clip_loss(img, txt, scale), by_hand, atol=1e-5), "same number as a loop, one pair at a time")
    neg = F.normalize(torch.randn(3, 64), dim=-1)
    rows = torch.cat([S, scale * img @ neg.T], dim=1)        # (5, 8): 3 extra wrong captions per picture
    by_hand = 0.0
    for i in range(5):
        by_hand += -torch.log(rows[i].exp()[i] / rows[i].exp().sum()) / 10
        by_hand += -torch.log(S[:, i].exp()[i] / S[:, i].exp().sum()) / 10
    mark(torch.allclose(clip_loss(img, txt, scale, neg), by_hand, atol=1e-5),
         "with 3 hard negatives: same number as the loop, rows widened to 8 captions")
    same = F.normalize(torch.ones(5, 64), dim=-1)
    mark(abs(clip_loss(same, same, scale).item() - math.log(5)) < 1e-5,
         f"everything identical -> log(5) = {math.log(5):.4f}, a 1-in-5 guess")

    print("3. the whole model")
    model = MiniCLIP().eval()
    with torch.no_grad():
        img = model.encode_images(torch.rand(3, 3, CANVAS, CANVAS))
        txt = model.encode_text(tokenize(["a red 7", "a blue 2 above a white 3", "a green 0 left of a red 1"]))
    mark(img.shape == (3, 64) and txt.shape == (3, 64), f"pictures -> {tuple(img.shape)}, captions -> {tuple(txt.shape)}")
    mark(torch.allclose(img.norm(dim=1), torch.ones(3)) and torch.allclose(txt.norm(dim=1), torch.ones(3)),
         "every output has length 1")
    print(f"   {count_params(model):,} parameters")
    print("All good." if ok_all else "Fix the WRONG lines above.")


def main():
    if "--check" in sys.argv:
        check()
        return
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()
    if args.eval:
        ckpt = torch.load(weights_path(args.name), map_location=device)
        model = build(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["model"])
        print(f"{args.name}: epoch {ckpt['epoch']}, {count_params(model):,} parameters, device {device}")
    else:
        model = build(vars(args)).to(device)
        train(model, args, device)
    evaluate(model, device, results_dir(args.name))


if __name__ == "__main__":
    main()
