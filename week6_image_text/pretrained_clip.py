"""Week 6 - a ready-made CLIP, shared by the two demos.

    pip install transformers "huggingface-hub<2" opencv-python

OpenAI's CLIP ViT-B/32 (2021), loaded through Hugging Face transformers. The
first run downloads it (about 600 MB) into ~/.cache/huggingface; after that it
loads from disk. We do not train it: it is used exactly as downloaded.

It is part 1's mini-CLIP, made bigger and trained on real photos:

                         mini-CLIP (part 1)        CLIP ViT-B/32
    picture              3 x 64 x 64               3 x 224 x 224
    patches              8 x 8 of 8 x 8 pixels     7 x 7 of 32 x 32 pixels
    tokens x numbers     65 x 128                  50 x 768
    blocks               4 + 4                     12 + 12
    words it knows       23 whole words            49,408 pieces of words
    shared space         64 numbers                512 numbers
    parameters           1,640,449                 151,277,313
    MACs per picture     57 million                4.4 billion
    trained on           2.4 million made-up pairs 400 million pairs from the internet

"ENCODE" means: run a picture (or a sentence) through its encoder and keep the
512 numbers that come out, divided by their length, exactly as encode_images and
encode_text did in part 1. Searching is then one matrix multiply: the sentence's
512 numbers against every picture's 512 numbers, highest score first.

Its scores are smaller than part 1's: a good match is about 0.3, not 0.9. Its
temperature is lower (it multiplies by 100 before the softmax, part 1's model by
about 35), so small gaps still count. Only the ranking matters.

The picture is resized so its short side is 224 pixels, then the middle
224 x 224 square is cut out. CLIP never sees the left and right edges of a wide
picture such as a video frame.
"""

import os
import subprocess
import sys
import warnings

import torch
import torch.nn.functional as F

MODEL_NAME = "openai/clip-vit-base-patch32"


def load_clip(device):
    """(model, processor). The processor turns pictures into 3 x 224 x 224 tensors
    and sentences into word-piece numbers: part 1's tokenize, for real English."""
    from transformers import CLIPModel, CLIPProcessor
    from transformers.utils import logging
    logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message=".*symlinks.*")           # a Windows cache notice
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    return model, processor


@torch.no_grad()
def encode_images(model, processor, pictures, device):
    """A list of PIL pictures -> (n, 512), each row of length 1, on the CPU."""
    pixels = processor(images=pictures, return_tensors="pt")["pixel_values"].to(device)   # (n, 3, 224, 224)
    out = model.get_image_features(pixel_values=pixels).pooler_output                    # (n, 512)
    return F.normalize(out, dim=-1).float().cpu()


@torch.no_grad()
def encode_text(model, processor, sentences, device):
    """A list of sentences -> (n, 512), each row of length 1, on the CPU."""
    words = processor(text=sentences, return_tensors="pt", padding=True, truncation=True).to(device)
    out = model.get_text_features(input_ids=words["input_ids"],
                                  attention_mask=words["attention_mask"]).pooler_output   # (n, 512)
    return F.normalize(out, dim=-1).float().cpu()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def file_name(sentence, limit=60):
    """'a dog on a sofa!' -> 'a_dog_on_a_sofa', for naming the result picture."""
    keep = "".join(ch if ch.isalnum() else "_" for ch in sentence.lower())
    return "_".join(part for part in keep.split("_") if part)[:limit] or "query"


def open_file(path):
    """Show a saved picture in the computer's own viewer."""
    if sys.platform.startswith("win"):
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.run(["open", path], check=False)
    else:
        subprocess.run(["xdg-open", path], check=False)


def ask(queries, prompt):
    """The --query sentences if any were given; otherwise ask, one at a time, until a blank line."""
    if queries:
        yield from queries
        return
    while True:
        try:
            sentence = input(prompt).strip()
        except EOFError:
            return
        if not sentence:
            return
        yield sentence
