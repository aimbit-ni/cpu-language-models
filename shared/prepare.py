#!/usr/bin/env python3
"""Makes the training text and the test files out of TinyStories, the same ones for all architectures.

    python3 shared/prepare.py                     downloads both files (2.2 GB), writes data/train.u16 (1.1 GB) and data/panel
    python3 shared/prepare.py --raw FOLDER        takes the 2 files from FOLDER

Source: https://huggingface.co/datasets/roneneldan/TinyStories, TinyStoriesV2-GPT4-train.txt and TinyStoriesV2-GPT4-valid.txt (license CDLA-Sharing-1.0).

An ID here is the ID of GPT-2 + 2. 0 ends a story and 1 starts one. The test files are 64 of the first 1,000 stories of the valid file, evenly spread. None of them is used for
training. `heldout` has them as they are. In `edited` everything before the last 128 IDs comes from the next stories: how much the loss of the last 128 IDs rises is the edit value.
"""

import argparse
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
TRAIN, VALID = "TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"
BETWEEN = "<|endoftext|>"
END, START, BREAK = 0, 1, 198 + 2  # a line break is the ID 198 of GPT-2
LAST, TESTS, FIRST_STORIES = 128, 64, 1000


def download(folder, name):
    target = folder / name
    if not target.exists():
        print(f"downloading {name}", flush=True)
        with urllib.request.urlopen(URL + name) as source, open(f"{target}.part", "wb") as out:
            shutil.copyfileobj(source, out, 1 << 22)
        os.replace(f"{target}.part", target)
    return target


def encode(tokenizer, stories):
    """The layout of the released TinyStories models: a line break, the story with 2 line breaks between its paragraphs, and a line break."""
    for row in tokenizer.encode_batch([story.strip() for story in stories], add_special_tokens=False):
        ids = [START, BREAK]
        for k, y in enumerate(row.ids):
            if y + 2 != BREAK:
                ids.append(y + 2)
            elif row.ids[k - 1] + 2 != BREAK:  # 1 or more line breaks become 2
                ids += [BREAK, BREAK]
        yield np.array(ids + [BREAK, END], dtype="<u2")


def pieces(path, size=1 << 25):
    """The stories of a file, some thousand at once."""
    rest = ""
    with open(path, encoding="utf-8") as file:
        while block := file.read(size):
            *stories, rest = (rest + block).split(BETWEEN)
            yield [s for s in stories if s.strip()]
    if rest.strip():
        yield [rest]


def write_files(folder, name, files):
    np.concatenate(files).astype("<u4").tofile(folder / f"{name}.u32")
    np.cumsum([0] + [len(f) for f in files]).astype("<u8").tofile(folder / f"{name}.offsets")


def write_panel(folder, own):
    edited = []
    for k, story in enumerate(own):
        front = max(len(story) - LAST, 0)
        other = np.resize(np.concatenate([own[(k + j) % len(own)] for j in range(1, 6)]), front) if front else story[:0]
        other = np.where(other < 2, story[:front], other)  # no story ends or starts in the new front
        edited.append(np.concatenate([other, story[front:]]))
    write_files(folder, "heldout", own)
    write_files(folder, "edited", edited)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, help="folder with the 2 files of TinyStories")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--stories", type=int, help="only so many stories for training, to try it out (the market needs at least 64M IDs)")
    args = parser.parse_args()
    panel, raw = args.out / "panel", args.raw or args.out / "raw"
    panel.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_pretrained("gpt2")

    # The valid file begins in the middle of a story, so its first piece is left out.
    stories = [s for piece in pieces(download(raw, VALID)) for s in piece][1:]
    chosen = np.linspace(0, FIRST_STORIES - 1, TESTS).astype(int)
    own = list(encode(tokenizer, [stories[k] for k in chosen]))
    write_panel(panel, own)
    print(f"{len(own)} test stories with {sum(map(len, own)) - len(own):,} answers", flush=True)

    ids = count = 0
    with open(args.out / "train.new", "wb") as out:
        for piece in pieces(download(raw, TRAIN)):
            piece = piece[:None if args.stories is None else args.stories - count]
            rows = list(encode(tokenizer, piece))
            if rows:
                np.concatenate(rows).tofile(out)
            ids, count = ids + sum(map(len, rows)), count + len(rows)
            print(f"\r{count:,} stories, {ids:,} IDs", end="", flush=True)
            if count == args.stories:
                break
    os.replace(args.out / "train.new", args.out / "train.u16")
    print()


if __name__ == "__main__":
    main()
