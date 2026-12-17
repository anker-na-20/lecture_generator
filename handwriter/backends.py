"""Word shaping contract and the real-stroke vector implementation."""
import math
import random
from collections import deque
from itertools import islice
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator, Optional, Protocol
import unicodedata

if TYPE_CHECKING:
    from .diffusion import RasterWord


@dataclass(frozen=True)
class Stroke:
    points: tuple
    width: float
    widths: tuple = ()


@dataclass(frozen=True)
class Glyph:
    text: str
    width: float
    strokes: tuple = ()
    missing: bool = False
    image: Optional["RasterWord"] = None


class Backend(Protocol):
    word_gap: float

    def shape(self, word: str) -> Iterator[Glyph]:
        """Yield consecutive units. Their text must reconstruct the word."""
        ...


def graphemes(text):
    """Keep decomposed Cyrillic characters together while preserving source text."""
    cluster = ""
    for char in text:
        if cluster and not unicodedata.category(char).startswith("M"):
            yield cluster
            cluster = ""
        cluster += char
    if cluster:
        yield cluster


def lettering_strokes(strokes):
    """Drop isolated pen taps from letters, keeping nearby detached marks."""
    # A single far-away point can also sneak into a continuous pointer stream.
    filtered = []
    for stroke in strokes:
        if len(stroke) < 5:
            filtered.append(stroke)
            continue
        kept = [stroke[0]]
        for previous, point, following in zip(stroke, stroke[1:], stroke[2:]):
            if (math.dist(previous[:2], following[:2]) <= 8
                    and min(math.dist(point[:2], previous[:2]), math.dist(point[:2], following[:2])) >= 48):
                continue
            kept.append(point)
        kept.append(stroke[-1])
        filtered.append(kept)
    if len(filtered) < 2:
        return filtered
    strokes = filtered

    bounds = []
    for stroke in strokes:
        xs, ys = zip(*((point[0], point[1]) for point in stroke))
        bounds.append((min(xs), min(ys), max(xs), max(ys)))
    bodies = [box for box in bounds if math.hypot(box[2] - box[0], box[3] - box[1]) > 8]
    if not bodies:
        return strokes

    kept = []
    for stroke, (left, top, right, bottom) in zip(strokes, bounds):
        if math.hypot(right - left, bottom - top) > 8:
            kept.append(stroke)
            continue
        for body_left, body_top, body_right, body_bottom in bodies:
            dx = max(body_left - right, left - body_right, 0)
            dy = max(body_top - bottom, top - body_bottom, 0)
            # A detached dot or accent may sit well above the body of the letter.
            if math.hypot(dx, dy) <= 24 or (dx <= 8 and dy <= 45):
                kept.append(stroke)
                break
    return kept


def template(sample, token=""):
    """Use the shared canvas guides (baseline y=184, x-height 64 px)."""
    strokes = sample["strokes"]
    if token and all(char.isalpha() or unicodedata.category(char).startswith("M") for char in token):
        strokes = lettering_strokes(strokes)
    left = min(point[0] for stroke in strokes for point in stroke)
    shaped = []
    budget = min(1.0, 384 / sum(map(len, strokes)))
    for stroke in strokes:
        count = max(2, round(len(stroke) * budget))
        if len(stroke) > count:
            stroke = [stroke[round(i * (len(stroke) - 1) / (count - 1))] for i in range(count)]
        points = tuple(((x - left) / 64, (y - 184) / 64) for x, y, _, _ in stroke)
        pressures = [point[3] for point in stroke if point[3] is not None]
        average = sum(pressures) / len(pressures) if pressures else 0.5
        if len(points) >= 4 and len(pressures) == len(points):
            widths = tuple(
                0.068 + 0.008 * round(5 * sum(pressures[max(0, i-2):i+3]) /
                                      len(pressures[max(0, i-2):i+3]))
                for i in range(len(pressures))
            )
            shaped.append(Stroke(points, max(widths), widths))
        else:
            shaped.append(Stroke(points, 0.068 + 0.04 * average))
    return tuple(shaped)


class VectorBackend:
    def __init__(self, profile, seed=0, *, width_variation=0, height_variation=0, line_variation=0):
        self.style = profile["style"]
        self.word_gap = self.style["word_gap"]
        self.rng = random.Random(seed)
        self.variation_rng = random.Random(f"{seed}:letter-variation")
        self.line_rng = random.Random(f"{seed}:line-variation")
        self.width_variation = width_variation / 100
        self.height_variation = height_variation / 100
        self.line_variation = line_variation / 100
        self.samples = {}
        for key, variants in profile["samples"].items():
            normalized = unicodedata.normalize("NFC", key)
            self.samples.setdefault(normalized, []).extend(template(sample, normalized) for sample in variants)
        self.lengths = sorted({sum(1 for _ in graphemes(key)) for key in self.samples}, reverse=True)
        self.drift = 0.0
        self.previous_variants = {}

    def shape(self, word):
        units = iter(graphemes(word))
        window = max(self.lengths, default=1)
        pending = deque(islice(units, window))
        stretch = self.rng.uniform(0.975, 1.025)
        tilt = self.style["slant"] + self.rng.uniform(-0.018, 0.018)
        self.drift = 0.76 * self.drift + self.rng.uniform(-0.035, 0.035)
        word_width = self.variation_rng.uniform(-0.24, 0.24) * self.width_variation
        word_height = self.variation_rng.uniform(-0.18, 0.18) * self.height_variation
        while pending:
            for length in self.lengths:
                if length > len(pending):
                    continue
                source = "".join(islice(pending, length))
                variants = self.samples.get(unicodedata.normalize("NFC", source))
                if variants:
                    key = unicodedata.normalize("NFC", source)
                    previous = self.previous_variants.get(key)
                    index = self.rng.randrange(len(variants))
                    if len(variants) > 1 and index == previous:
                        index = (index + self.rng.randrange(1, len(variants))) % len(variants)
                    self.previous_variants[key] = index
                    width = 1 + word_width + self.variation_rng.uniform(-0.08, 0.08) * self.width_variation
                    height = 1 + word_height + self.variation_rng.uniform(-0.12, 0.12) * self.height_variation
                    yield self._place(source, variants[index], stretch, tilt, width, height)
                    break
            else:
                length = 1
                yield Glyph(pending[0], 0.66 + self.style["letter_gap"], missing=True)
            for _ in range(length):
                pending.popleft()
            pending.extend(islice(units, length))

    def line_offset(self, size):
        return self.line_rng.uniform(-0.22, 0.22) * size * self.line_variation

    def discretionary_hyphen(self):
        variants = self.samples.get("-")
        if variants:
            return self._place("", variants[0], 1.0, self.style["slant"])
        return None

    def _place(self, source, template_strokes, stretch, tilt, width=1, height=1):
        warped = [
            Stroke(tuple(((x - y * tilt) * stretch * width, y * stretch * height + self.drift)
                         for x, y in stroke.points), stroke.width * stretch,
                   tuple(width * stretch for width in stroke.widths))
            for stroke in template_strokes
        ]
        left = min(x - stroke.width / 2 for stroke in warped for x, _ in stroke.points)
        right = max(x + stroke.width / 2 for stroke in warped for x, _ in stroke.points)
        gap = self.style["letter_gap"]
        before, after = gap / 2, gap / 2
        if source in {".", ",", "!", "?", ";", ":", "…", "»", ")", "]"}:
            before *= 0.3
        if source in {"«", "(", "[", "„", "“"}:
            after *= 0.3
        strokes = tuple(
            Stroke(tuple((x - left + before, y) for x, y in stroke.points), stroke.width, stroke.widths)
            for stroke in warped
        )
        return Glyph(source, max(0.16, right - left + before + after), strokes)


def stroke_path(points):
    """Smooth by joining quadratic curves at segment midpoints."""
    first = points[0]
    yield "M", first
    if len(points) == 1:
        yield "L", (first[0] + 0.01, first[1])
        return
    for control, following in zip(points[1:-1], points[2:]):
        midpoint = tuple((a + b) / 2 for a, b in zip(control, following))
        yield "Q", (*control, *midpoint)
    yield "L", points[-1]
