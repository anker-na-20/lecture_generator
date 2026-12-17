"""Document input and bounded-page layout."""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from .backends import Backend, Glyph
from .hyphenation import russian_breaks

WIDTH, HEIGHT = 210.0, 297.0  # A4, mm
FORMATS = {".txt", ".md", ".markdown", ".docx"}
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class Settings:
    margin: tuple = (17.0, 18.0, 17.0, 18.0)  # top, right, bottom, left
    size: float = 3.1
    leading: float = 8.0
    paper: str = "grid"
    color: str = "#223b78"
    paper_color: str = "#ffffff"
    rule_color: str = "#cdd9e9"
    width_variation: float = 0
    height_variation: float = 0
    line_variation: float = 0

    def __post_init__(self):
        if any(type(value) not in (int, float) or not 0 <= value <= 100
               for value in (self.width_variation, self.height_variation, self.line_variation)):
            raise ValueError("Разброс должен быть числом от 0 до 100")
        if len(self.margin) != 4 or any(not 2 <= edge <= 90 for edge in self.margin):
            raise ValueError("Поля должны быть в диапазоне 2–90 мм")
        if not 1 <= self.size <= 15 or not 2 <= self.leading <= 45:
            raise ValueError("Размер почерка 1–15 мм, межстрочный интервал 2–45 мм")
        if self.paper not in {"grid", "dotted", "lined", "blank"}:
            raise ValueError("Тип бумаги: grid, dotted, lined или blank")
        if any(not re.fullmatch(r"#[0-9a-fA-F]{6}", color)
               for color in (self.color, self.paper_color, self.rule_color)):
            raise ValueError("Цвет должен иметь формат #RRGGBB")


@dataclass
class Report:
    missing: Counter = field(default_factory=Counter)
    pages: int = 0

    def as_dict(self):
        return {"pages": self.pages, "missing": dict(self.missing),
                "missing_count": sum(self.missing.values())}


@dataclass(frozen=True)
class Placement:
    glyph: Glyph
    x: float
    baseline: float
    size: float


@dataclass
class Page:
    glyphs: list = field(default_factory=list)


def text_lines(stream, markdown=False):
    for raw in stream:
        line = raw.rstrip("\r\n")
        heading = re.fullmatch(r" {0,3}(#{1,6})[ \t]+(.*)", line) if markdown else None
        if heading:
            yield heading[2], len(heading[1])
        else:
            yield line, 0


def document_lines(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        with path.open(encoding="utf-8-sig") as stream:
            yield from text_lines(stream, ext != ".txt")
        return
    if ext != ".docx":
        raise ValueError(f"Неподдерживаемый формат: {ext}")
    yield from docx_lines(path)


def docx_lines(path):
    p, t, tab, br, cr, pstyle = (
        WORD_NS + tag for tag in ("p", "t", "tab", "br", "cr", "pStyle")
    )
    with ZipFile(path) as archive, archive.open("word/document.xml") as stream:
        stack = []
        for event, elem in ElementTree.iterparse(stream, events=("start", "end")):
            if event == "start":
                stack.append(elem)
                continue
            stack.pop()
            if elem.tag != p:
                # Keep children while the paragraph is still being read.
                if not any(parent.tag == p for parent in stack) and stack:
                    stack[-1].remove(elem)
                continue
            parts, heading = [], 0
            for node in elem.iter():
                if node.tag == t:
                    parts.append(node.text or "")
                elif node.tag == tab:
                    parts.append("\t")
                elif node.tag in (br, cr):
                    parts.append("\n")
                elif node.tag == WORD_NS + "noBreakHyphen":
                    parts.append("\u2011")
                elif node.tag == WORD_NS + "softHyphen":
                    parts.append("\u00ad")
                elif node.tag == WORD_NS + "sym":
                    code = node.get(WORD_NS + "char", "")
                    if re.fullmatch(r"[0-9a-fA-F]{1,4}", code):
                        point = int(code, 16)
                        parts.append(chr(point) if not 0xD800 <= point <= 0xDFFF else "\ufffd")
                elif node.tag == pstyle:
                    style = node.get(WORD_NS + "val", "")
                    match = re.fullmatch(r"(?:Heading|Заголовок)([1-6])", style, re.I)
                    if match:
                        heading = int(match[1])
            for line in "".join(parts).split("\n"):
                yield line, heading
            if stack:
                stack[-1].remove(elem)


def _vertical_bounds(glyph):
    if not glyph.strokes:
        return -1.0, 0.1
    return (
        min(y - stroke.width / 2 for stroke in glyph.strokes for _, y in stroke.points),
        max(y + stroke.width / 2 for stroke in glyph.strokes for _, y in stroke.points),
    )


SIZE_MARKUP = re.compile(r"\\\*|(?<!\*)(\*{1,2})(?![\s*])((?:\\\*|[^*])+?)(?<!\s)\1(?!\*)")
WHITESPACE = " \t\u00a0"


def sized_tokens(line):
    """Keep size changes inside a word together for line wrapping."""
    runs = []
    start = 0
    for match in SIZE_MARKUP.finditer(line):
        runs.append((line[start:match.start()], 1.0))
        marker, content = match.groups()
        if marker:
            runs.append((content.replace(r"\*", "*"), 1.45 if marker == "*" else 0.75))
        else:
            runs.append(("*", 1.0))
        start = match.end()
    runs.append((line[start:], 1.0))
    word = []
    for text, factor in runs:
        for part in re.findall(r"[ \t\u00a0]+|[^ \t\u00a0]+", text):
            if part[0] in WHITESPACE:
                if word:
                    yield word
                    word = []
                yield [(part, factor)]
            else:
                if word and word[-1][1] == factor:
                    previous, _ = word.pop()
                    part = previous + part
                word.append((part, factor))
    if word:
        yield word


def layout(lines, backend: Backend, settings: Settings, report: Report):
    top, right, bottom, left = settings.margin
    usable = WIDTH - left - right
    y = top
    rule_step = 5 if settings.paper in {"grid", "dotted"} else settings.leading if settings.paper == "lined" else None

    def baseline_at(minimum, descent):
        if rule_step:
            snapped = math.ceil((minimum - 1e-8) / rule_step) * rule_step
            if snapped + descent <= HEIGHT - bottom or has_rows:
                return snapped
        return minimum

    page = Page()
    has_rows = False

    line_offset = getattr(backend, "line_offset", lambda size: 0)

    def commit(row, size, heading):
        nonlocal page, y, has_rows
        ascend, descend = 1.0, 0.13
        for glyph, _, scale in row:
            low, high = _vertical_bounds(glyph)
            ascend = max(ascend, -low * scale / size)
            descend = max(descend, high * scale / size)
        offset = line_offset(size) if row else 0
        baseline = max(top + ascend * size, baseline_at(y + ascend * size, descend * size) + offset)
        if has_rows and baseline + descend * size > HEIGHT - bottom:
            report.pages += 1
            yield page
            page, y, has_rows = Page(), top, False
            baseline = max(top + ascend * size, baseline_at(y + ascend * size, descend * size) + offset)
        for glyph, x, scale in row:
            if glyph.missing:
                report.missing[glyph.text] += 1
            page.glyphs.append(Placement(glyph, left + x, baseline, scale))
        has_rows = True
        y = baseline - ascend * size + max(settings.leading, (ascend + descend + 0.24) * size)
        if offset:
            y += size * 0.22 * settings.line_variation / 100
        if heading:
            y += size * 0.15

    make_hyphen = getattr(backend, "discretionary_hyphen", None)

    for line, heading in lines:
        size = settings.size * (1.42 if heading == 1 else 1.23 if heading else 1)
        row, x = [], 0.0
        for runs in sized_tokens(line):
            token = "".join(part for part, _ in runs)
            if token[0] in WHITESPACE:
                x += sum(4 if char == "\t" else 1 for char in token) * size * runs[0][1] * backend.word_gap
                continue
            pending, width = [], 0.0
            overlong = False
            shaped = ((glyph, size * factor) for part, factor in runs for glyph in backend.shape(part))
            for glyph, requested_size in shaped:
                scaled = min(requested_size, usable / glyph.width)
                advance = glyph.width * scaled
                if not overlong and width + advance <= usable + 1e-7:
                    pending.append((glyph, scaled, advance))
                    width += advance
                    continue
                if not overlong:
                    if row:
                        yield from commit(row, size, heading)
                    row, x, overlong = [], 0.0, True
                    row = [(item, sum_x, scale) for (item, scale, _), sum_x in _offsets(pending)]
                    x = width
                    pending.clear()
                if row and x + advance > usable + 1e-7:
                    yield from commit(row, size, heading)
                    row, x = [], 0.0
                row.append((glyph, x, scaled))
                x += advance
            if not overlong:
                if x + width > usable + 1e-7:
                    if row:
                        hyphen = make_hyphen() if make_hyphen and usable - x >= size else None
                        if hyphen:
                            cut = _hyphen_cut(token, pending, usable - x - hyphen.width * size)
                            if cut:
                                for glyph, scale, advance in pending[:cut]:
                                    row.append((glyph, x, scale))
                                    x += advance
                                row.append((hyphen, x, size))
                                pending = pending[cut:]
                        yield from commit(row, size, heading)
                    row, x = [], 0.0
                for glyph, scale, advance in pending:
                    row.append((glyph, x, scale))
                    x += advance
        yield from commit(row, size, heading)
    if has_rows or report.pages == 0:
        report.pages += 1
        yield page


def _hyphen_cut(word, pending, available):
    breaks = russian_breaks(word)
    if not breaks:
        return 0
    fit = offset = 0
    width = 0.0
    for index, (glyph, _, advance) in enumerate(pending[:-1], 1):
        width += advance
        if width > available:
            break
        offset += len(glyph.text)
        if offset in breaks:
            fit = index
    return fit


def _offsets(pending):
    x = 0.0
    for item in pending:
        yield item, x
        x += item[2]


def missing_codepoints(text):
    return [f"U+{ord(char):04X} {unicodedata.name(char, 'UNKNOWN')}" for char in text]
