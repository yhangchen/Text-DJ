"""Selection, layout and a portable renderer for the default Text-DJ grid."""
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

POSITIONS = (6, 8, 12)


def select(query, candidates, count=9, *, unique=False):
    """Greedy minimum mean cosine, following the archived selector."""
    x = np.asarray(candidates, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    if x.ndim != 2 or q.shape != (x.shape[1],) or not 0 <= count <= len(x):
        raise ValueError("Invalid embedding shape or distractor count")
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or not np.isfinite(q).all() or not norms.all() or not np.linalg.norm(q):
        raise ValueError("Expected finite nonzero embeddings")
    x = x / norms[:, None]
    selected = []
    context = [q / np.linalg.norm(q)]
    for _ in range(count):
        scores = (np.stack(context) @ x.T).mean(axis=0)
        if unique:
            scores[selected] = np.inf
        index = int(scores.argmin())
        selected.append(index)
        context.append(x[index])
    return selected


def arrange(targets, others):
    if len(targets) != 3 or len(others) != 9:
        raise ValueError("Expected three targets and nine distractors")
    target, other = iter(targets), iter(others)
    return [(next(target), True) if i in POSITIONS else (next(other), False)
            for i in range(1, 13)]


def colors(rng):
    # Choose black or white using WCAG relative luminance.
    bg = tuple(rng.randrange(256) for _ in range(3))
    def linear(c):
        c /= 255
        return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
    y = sum(w * linear(c) for c, w in zip(bg, (.2126, .7152, .0722)))
    return bg, "black" if (y + .05) / .05 >= 4.5 else "white"


def fit(draw, text, font_path):
    for size in range(50, 13, -2):
        font = (ImageFont.truetype(str(font_path), size) if font_path
                else ImageFont.load_default(size=size))
        lines = [""]
        for word in text.split():
            candidate = (lines[-1] + " " + word).strip()
            if lines[-1] and draw.textlength(candidate, font=font) > 450:
                lines.append(word)
            else:
                lines[-1] = candidate
        block = "\n".join(lines)
        x, y, right, bottom = draw.multiline_textbbox((0, 0), block, font=font, align="center")
        if right - x <= 450 and bottom - y <= 450:
            return block, font, (250 - (x + right) / 2, 250 - (y + bottom) / 2)
    raise ValueError("Tile text does not fit. Check the input or font.")


def render(items, seed=0, font_path: Path | None = None):
    if len(items) != 12:
        raise ValueError("Expected twelve tiles")
    rng = random.Random(seed)
    canvas = Image.new("RGB", (1500, 2120), "white")
    draw = ImageDraw.Draw(canvas)
    number = ImageFont.load_default(size=22)
    for i, (text, target) in enumerate(items):
        x, y = (i % 3) * 500, (i // 3) * 530
        bg, fg = ("white", "red") if target else colors(rng)
        draw.rectangle((x, y, x + 499, y + 499), fill=bg,
                       outline="red" if target else None, width=6)
        block, font, (dx, dy) = fit(draw, text, font_path)
        draw.multiline_text((x + dx, y + dy), block, fill=fg, font=font, align="center")
        draw.text((x + 250, y + 515), str(i + 1), font=number, fill="black", anchor="mm")
    return canvas
