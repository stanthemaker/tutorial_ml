"""Week 6 - shared plumbing: the pictures, their captions, and the tokenizer.

THE DATA: MNIST SCENES
----------------------
Every image is a 64 x 64 colour picture of one or two MNIST digits. Each digit
is painted one of five colours, and every picture comes with a caption that
says exactly what is in it:

    one digit    "a red 7"                     anywhere on the canvas
    two digits   "a red 7 left of a blue 2"    side by side
                 "a green 3 above a white 8"   one on top of the other

A two-digit picture can be described either way round, and the caption picks
one at random: "a red 7 left of a blue 2" and "a blue 2 right of a red 7" are
the same picture. The model has to learn that they mean the same thing.

Pictures are made fresh for every batch from the 60,000 MNIST training digits,
so the model never sees the same picture twice. The test pictures are made from
the 10,000 MNIST test digits, with a fixed seed, so they are the same every run.

Because the captions come from a template, the right answer is always known
exactly. That is the point of using made-up pictures: every model this week can
be graded by a script, not by eye.

HELD-OUT PAIRS
--------------
Ten (colour, digit) pairs never appear in training:

    red    never 0, 4, 8          blue    never 2, 6
    green  never 1, 5, 9          yellow  never 3, 7         white  always allowed

So the model sees "red" (on 1, 2, 3, ...) and sees "0" (in green, blue, ...),
but never a red 0. The test pictures use all 50 pairs, so we can ask: does it
recognise a red 0 anyway? Week 5's lookup table of 10 labels had no way to ask
for something it was not trained on; a sentence does.

THE TOKENIZER
-------------
A network takes numbers, not words. The tokenizer gives each word a number
(its row in VOCAB), puts <cls> in front, and fills the rest with <pad>:

    "a red 7"  ->  <cls>  a   red  7  <pad> <pad> <pad> <pad> <pad>
               ->    1    2   13   10   0     0     0     0     0

Every caption becomes 9 numbers, so a batch of captions is one tensor. Real
models split text into pieces of words rather than whole words, so they can
spell out words they have never seen; with 23 words we do not need to.
"""

import os
import platform

import torch
from torchvision import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")      # the repo's shared data/ folder
CKPT_DIR = os.path.join(HERE, "checkpoints")
RESULTS = os.path.join(HERE, "results")

CANVAS = 64              # pictures are 3 x 64 x 64
DIGIT = 28               # an MNIST digit is 28 x 28
FAR = CANVAS - DIGIT     # 36: the largest top-left corner that keeps a digit on the canvas

COLOURS = ["red", "green", "blue", "yellow", "white"]
RGB = torch.tensor([[1.00, 0.25, 0.25],      # red
                    [0.25, 1.00, 0.25],      # green
                    [0.30, 0.50, 1.00],      # blue (pure blue is too dark to see on black)
                    [1.00, 1.00, 0.25],      # yellow
                    [1.00, 1.00, 1.00]])     # white
NUM_COLOURS = len(COLOURS)


def held_out_colour(digit):
    """The one colour this digit never has in training: 0 -> red, 1 -> green,
    2 -> blue, 3 -> yellow, 4 -> red, ... Never white, so the plain white MNIST
    digits used for the zero-shot test are all seen pairs."""
    return digit % 4


# ---------------------------------------------------------------- tokenizer

VOCAB = (["<pad>", "<cls>", "a"]
         + [str(d) for d in range(10)]
         + COLOURS
         + ["left", "right", "of", "above", "below"])
WORD_ID = {w: i for i, w in enumerate(VOCAB)}
PAD, CLS = WORD_ID["<pad>"], WORD_ID["<cls>"]
MAX_LEN = 9              # <cls> + the longest caption, "a red 7 left of a blue 2"


def tokenize(captions):
    """A list of n captions -> an n x 9 tensor of word numbers (see the docstring at the top)."""
    ids = torch.full((len(captions), MAX_LEN), PAD, dtype=torch.long)
    for i, caption in enumerate(captions):
        words = caption.split()
        unknown = [w for w in words if w not in WORD_ID]
        if unknown:
            raise ValueError(f"{caption!r}: the model does not know {unknown}. It knows: {' '.join(VOCAB[2:])}")
        ids[i, :1 + len(words)] = torch.tensor([CLS] + [WORD_ID[w] for w in words])
    return ids


# ---------------------------------------------------------------- the pictures

def describe(colour, digit):
    return f"a {COLOURS[colour]} {digit}"


def all_captions():
    """Every different picture there can be, each written one way:
    50 one-digit + 2,500 side by side + 2,500 stacked = 5,050."""
    things = [(c, d) for d in range(10) for c in range(NUM_COLOURS)]
    one = [describe(c, d) for c, d in things]
    side = [f"{describe(*a)} left of {describe(*b)}" for a in things for b in things]
    stacked = [f"{describe(*a)} above {describe(*b)}" for a in things for b in things]
    return one + side + stacked


class Scenes:
    """Makes MNIST scene pictures and their captions. See the docstring at the top.

        scenes = Scenes(device)                       # the 60,000 training digits
        images, captions, canonical = scenes.sample(256)

        images     n x 3 x 64 x 64, pixels in [0, 1], on the device
        captions   n strings, two-digit ones written either way round at random
        canonical  n strings, always written one way (left-to-right, top-to-bottom),
                   so two captions mean the same picture exactly when these match
    """

    def __init__(self, device, train=True):
        ds = datasets.MNIST(root=DATA, train=train, download=True)
        self.digits = ds.data.to(device).float().div(255)          # N x 28 x 28, in [0, 1]
        self.labels = ds.targets                                   # N, on the CPU
        self.device = device
        self.train = train

    def _things(self, n, g):
        """n random (MNIST image, colour) choices. In training the held-out pair is skipped."""
        idx = torch.randint(0, len(self.digits), (n,), generator=g)
        digit = self.labels[idx]
        if self.train:
            colour = torch.randint(0, NUM_COLOURS - 1, (n,), generator=g)   # one of the 4 allowed
            colour = colour + (colour >= held_out_colour(digit)).long()      # step over the held-out one
        else:
            colour = torch.randint(0, NUM_COLOURS, (n,), generator=g)
        return idx, digit, colour

    def _paint(self, canvas, idx, colour, x0, y0):
        """Paint each MNIST image into its canvas at (x0, y0), in its colour."""
        n, dev = len(idx), self.device
        rows = (y0[:, None] + torch.arange(DIGIT))[:, :, None].to(dev)    # n x 28 x 1
        cols = (x0[:, None] + torch.arange(DIGIT))[:, None, :].to(dev)    # n x 1 x 28
        layer = torch.zeros(n, CANVAS, CANVAS, device=dev)
        layer[torch.arange(n, device=dev)[:, None, None], rows, cols] = self.digits[idx.to(dev)]
        paint = layer[:, None] * RGB[colour].to(dev)[:, :, None, None]   # n x 3 x 64 x 64
        return torch.maximum(canvas, paint)

    def sample(self, n, generator=None, two_digit_fraction=0.5):
        g = generator
        two = torch.rand(n, generator=g) < two_digit_fraction
        stacked = torch.rand(n, generator=g) < 0.5                  # two digits: stacked or side by side
        flip = torch.rand(n, generator=g) < 0.5                     # say it the other way round
        idx1, d1, c1 = self._things(n, g)                           # left (or top, or the only) digit
        idx2, d2, c2 = self._things(n, g)                           # right (or bottom) digit
        anywhere = lambda: torch.randint(0, FAR + 1, (n,), generator=g)
        near = lambda: torch.randint(0, 5, (n,), generator=g)       # 0..4: the first half
        far = lambda: torch.randint(FAR - 4, FAR + 1, (n,), generator=g)   # 32..36: the second half

        # first digit: anywhere if it is alone, else in the left (or top) half
        x1 = torch.where(two & ~stacked, near(), anywhere())
        y1 = torch.where(two & stacked, near(), anywhere())
        # second digit: in the right (or bottom) half
        x2 = torch.where(stacked, anywhere(), far())
        y2 = torch.where(stacked, far(), anywhere())

        canvas = torch.zeros(n, 3, CANVAS, CANVAS, device=self.device)
        canvas = self._paint(canvas, idx1, c1, x1, y1)
        second = self._paint(canvas, idx2, c2, x2, y2)
        images = torch.where(two.to(self.device)[:, None, None, None], second, canvas)

        captions, canonical = [], []
        two, stacked, flip = two.tolist(), stacked.tolist(), flip.tolist()
        c1, d1, c2, d2 = c1.tolist(), d1.tolist(), c2.tolist(), d2.tolist()
        for i in range(n):
            a, b = describe(c1[i], d1[i]), describe(c2[i], d2[i])
            if not two[i]:
                captions.append(a); canonical.append(a)
                continue
            word, back = ("above", "below") if stacked[i] else ("left of", "right of")
            canonical.append(f"{a} {word} {b}")
            captions.append(f"{b} {back} {a}" if flip[i] else f"{a} {word} {b}")
        return images, captions, canonical


def test_scenes(device, n=10_000, seed=0):
    """The fixed test pictures: n scenes from the MNIST test digits, all 50 pairs allowed."""
    return Scenes(device, train=False).sample(n, generator=torch.Generator().manual_seed(seed))


def mnist_test_centred(device):
    """The 10,000 plain MNIST test digits, white, in the middle of the 64 x 64 canvas."""
    scenes = Scenes(device, train=False)
    n = len(scenes.digits)
    canvas = torch.zeros(n, 3, CANVAS, CANVAS, device=device)
    mid = torch.full((n,), FAR // 2)
    white = torch.full((n,), COLOURS.index("white"))
    images = scenes._paint(canvas, torch.arange(n), white, mid, mid)
    return images, scenes.labels.to(device)


# ---------------------------------------------------------------- grading captions

def split_caption(canonical):
    """'a red 7 left of a blue 2' -> (('red', '7'), 'left of', ('blue', '2'));
    'a red 7' -> (('red', '7'), None, None)."""
    w = canonical.split()
    if len(w) == 3:
        return (w[1], w[2]), None, None
    return (w[1], w[2]), " ".join(w[3:-3]), (w[-2], w[-1])


def is_held_out(colour, digit):
    return COLOURS.index(colour) == held_out_colour(int(digit))


def mentions_held_out(caption):
    first, _, second = split_caption(caption)
    return is_held_out(*first) or (second is not None and is_held_out(*second))


def shuffled_captions(canonical):
    """For a two-digit caption, two wrong captions made of exactly the same words:
        true              a red 7 left of a blue 2
        colours swapped   a blue 7 left of a red 2      same digits, same places, wrong colours
        digits swapped    a blue 2 left of a red 7      the two digits change places
    A model that only notices which words are present cannot tell any of them
    apart. None where the swap changes nothing (both digits the same colour, ...)."""
    (c1, d1), between, (c2, d2) = split_caption(canonical)
    colours = f"a {c2} {d1} {between} a {c1} {d2}" if c1 != c2 else None
    digits = f"a {c2} {d2} {between} a {c1} {d1}" if (c1, d1) != (c2, d2) else None
    return colours, digits


# ---------------------------------------------------------------- housekeeping

def weights_path(name):
    """checkpoints/<name>.pt -- the folder is not in git, so create it."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    return os.path.join(CKPT_DIR, f"{name}.pt")


def results_dir(name):
    path = os.path.join(RESULTS, name)
    os.makedirs(path, exist_ok=True)
    return path


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_name(device):
    """A readable name for the logs, so a timing says which machine it came from."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple {platform.machine()} GPU (MPS)"
    return f"CPU ({platform.processor() or platform.machine()})"
