"""Vector SVG and streaming PDF 1.4 output."""
import base64
import io
import json
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

from .backends import stroke_path
from .profiles import atomic_write
from .render import HEIGHT, WIDTH, Report, layout, missing_codepoints

PT = 72 / 25.4


@contextmanager
def staged_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def paper_lines(settings):
    if settings.paper in {"blank", "dotted"}:
        return
    if settings.paper == "grid":
        for x in range(5, int(WIDTH), 5):
            yield x, 0, x, HEIGHT
    step = 5 if settings.paper == "grid" else settings.leading
    y = step
    while y < HEIGHT:
        yield 0, y, WIDTH, y
        y += step


def paper_dots(settings):
    if settings.paper == "dotted":
        for y in range(5, int(HEIGHT), 5):
            for x in range(5, int(WIDTH), 5):
                yield x, y


def pdf_rgb(hex_color):
    return " ".join(f"{int(hex_color[i:i+2], 16) / 255:.4f}" for i in (1, 3, 5))


def paths(page):
    for item in page.glyphs:
        if item.glyph.image:
            continue
        if item.glyph.missing:
            width = item.glyph.width * item.size
            x, y = item.x + width * 0.17, item.baseline - item.size * 0.79
            right, bottom = item.x + width * 0.81, item.baseline
            yield True, item.size * 0.06, (
                ("M", (x, y)), ("L", (right, y)), ("L", (right, bottom)),
                ("L", (x, bottom)), ("L", (x, y)), ("L", (right, bottom)),
            )
            continue
        for stroke in item.glyph.strokes:
            points = tuple((item.x + x * item.size, item.baseline + y * item.size)
                           for x, y in stroke.points)
            if stroke.widths:
                for width, commands in pressure_paths(points, stroke.widths):
                    yield False, width * item.size, commands
            else:
                yield False, stroke.width * item.size, stroke_path(points)


def pressure_paths(points, widths):
    commands = iter(stroke_path(points))
    group = [next(commands)]
    width = widths[1]
    for command, next_width in zip(commands, widths[1:]):
        if next_width != width:
            previous = group[-1][1][-2:]
            yield width, group
            width, group = next_width, [("M", previous)]
        group.append(command)
    yield width, group


def images(page):
    for item in page.glyphs:
        if item.glyph.image:
            image = item.glyph.image
            height = item.size
            yield item.x, item.baseline - height, image.width / image.height * height, height, image


def tinted_png(image, color):
    from PIL import Image

    shade = Image.frombytes("L", (image.width, image.height), image.gray)
    ink = Image.new("RGBA", shade.size, color)
    ink.putalpha(shade.point(lambda value: 255 - value))
    data = io.BytesIO()
    ink.save(data, format="PNG")
    return data.getvalue()


def svg_page(page, settings):
    yield f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}mm" height="{HEIGHT}mm" viewBox="0 0 {WIDTH} {HEIGHT}">\n'
    yield f'<rect width="100%" height="100%" fill="{settings.paper_color}"/>\n<g fill="none" stroke="{settings.rule_color}" stroke-width=".16">\n'
    for x, y, right, bottom in paper_lines(settings):
        yield f'<path d="M{x:.3f} {y:.3f} L{right:.3f} {bottom:.3f}"/>\n'
    if settings.paper == "dotted":
        for x, y in paper_dots(settings):
            yield f'<circle cx="{x}" cy="{y}" r=".23" fill="{settings.rule_color}" stroke="none"/>\n'
    yield '</g>\n<g fill="none" stroke-linecap="round" stroke-linejoin="round">\n'
    for missing, width, commands in paths(page):
        color = "#c43842" if missing else settings.color
        data = " ".join(op + " ".join(f"{value:.3f}" for value in values) for op, values in commands)
        yield f'<path stroke="{color}" stroke-width="{width:.3f}" d="{data}"/>\n'
    yield '</g>\n'
    for x, y, width, height, image in images(page):
        data = base64.b64encode(tinted_png(image, settings.color)).decode("ascii")
        yield f'<image x="{x:.3f}" y="{y:.3f}" width="{width:.3f}" height="{height:.3f}" href="data:image/png;base64,{data}"/>\n'
    yield '</svg>\n'


def pdf_page(page, settings):
    yield f"q {PT:.9f} 0 0 {-PT:.9f} 0 {HEIGHT * PT:.6f} cm"
    yield f"{pdf_rgb(settings.paper_color)} rg 0 0 {WIDTH} {HEIGHT} re f"
    yield f"1 J 1 j .16 w {pdf_rgb(settings.rule_color)} RG"
    for x, y, right, bottom in paper_lines(settings):
        yield f"{x:.3f} {y:.3f} m {right:.3f} {bottom:.3f} l S"
    if settings.paper == "dotted":
        yield ".46 w"
        for x, y in paper_dots(settings):
            yield f"{x} {y} m {x + 0.001:.3f} {y} l S"
    color = tuple(int(settings.color[i:i+2], 16) / 255 for i in (1, 3, 5))
    last_style = None
    for missing, width, segments in paths(page):
        style = (missing, round(width, 4))
        if style != last_style:
            rgb = (0.769, 0.22, 0.259) if missing else color
            yield f"{width:.4f} w " + " ".join(f"{channel:.4f}" for channel in rgb) + " RG"
            last_style = style
        current = None
        for op, values in segments:
            if op == "Q":
                cx, cy, x, y = values
                px, py = current
                values = (px + (cx - px) * 2 / 3, py + (cy - py) * 2 / 3,
                          x + (cx - x) * 2 / 3, y + (cy - y) * 2 / 3, x, y)
            current = values[-2:]
            yield " ".join(f"{value:.3f}" for value in values) + " " + {"M": "m", "L": "l", "Q": "c"}[op]
        yield "S"
    palette = [bytes(round(255 - (255 - value) * (1 - channel)) for channel in color)
               for value in range(256)]
    for x, y, w, h, image in images(page):
        yield f"q /InkMultiply gs {w:.3f} 0 0 {-h:.3f} {x:.3f} {y+h:.3f} cm"
        yield f"BI /W {image.width} /H {image.height} /CS /RGB /BPC 8 /F /AHx ID"
        yield b"".join(palette[value] for value in image.gray).hex() + ">\nEI\nQ"
    yield "Q"


def pdf_document(stream, pages, settings):
    # Spool xref offsets so the page count doesn't determine RAM use.
    with TemporaryFile() as offsets:
        stream.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

        def start(obj):
            offsets.seek((obj - 1) * 8)
            offsets.write(struct.pack(">Q", stream.tell()))
            stream.write(f"{obj} 0 obj\n".encode())

        start(1)
        stream.write(b"<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        count = 0
        for count, page in enumerate(pages, 1):
            obj = 2 * count + 1
            start(obj)
            stream.write(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH * PT:.5f} {HEIGHT * PT:.5f}] "
                f"/Resources << /ExtGState << /InkMultiply << /Type /ExtGState /BM /Multiply >> >> >> /Contents {obj + 1} 0 R >>\nendobj\n".encode()
            )
            start(obj + 1)
            stream.write(b"<< /Length ")
            length_offset = stream.tell()
            stream.write(b"000000000000 /Filter /FlateDecode >>\nstream\n")
            content_start = stream.tell()
            compressor = zlib.compressobj()
            for command in pdf_page(page, settings):
                stream.write(compressor.compress(command.encode("ascii") + b"\n"))
            stream.write(compressor.flush())
            content_end = stream.tell()
            stream.seek(length_offset)
            stream.write(f"{content_end - content_start:012d}".encode())
            stream.seek(content_end)
            stream.write(b"\nendstream\nendobj\n")

        start(2)
        stream.write(f"<< /Type /Pages /Count {count} /Kids [\n".encode())
        for page_no in range(1, count + 1):
            stream.write(f"{2 * page_no + 1} 0 R\n".encode())
        stream.write(b"] >>\nendobj\n")
        startxref = stream.tell()
        size = 2 * count + 3
        stream.write(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
        offsets.seek(0)
        for _ in range(1, size):
            offset = struct.unpack(">Q", offsets.read(8))[0]
            stream.write(f"{offset:010d} 00000 n \n".encode())
        stream.write(f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{startxref}\n%%EOF\n".encode())


def with_svg_preview(pages, settings, path):
    first = next(pages)
    with staged_file(path) as stream:
        for chunk in svg_page(first, settings):
            stream.write(chunk.encode())
    yield first
    yield from pages


def render_document(lines, backend, settings, output, preview=False, metadata=None, first_svg=None):
    output = Path(output)
    report = Report()
    pages = layout(lines, backend, settings, report)
    if output.suffix.lower() == ".pdf" and not preview:
        if first_svg is not None:
            pages = with_svg_preview(pages, settings, first_svg)
        with staged_file(output) as stream:
            pdf_document(stream, pages, settings)
    elif output.suffix.lower() == ".svg":
        for index, page in enumerate(pages, 1):
            path = output if index == 1 else output.with_name(f"{output.stem}.page-{index:04}.svg")
            with staged_file(path) as stream:
                for chunk in svg_page(page, settings):
                    stream.write(chunk.encode())
            if preview:
                pages.close()
                break
    else:
        raise ValueError("Выходной формат должен быть .pdf или .svg; предпросмотр использует .svg")

    result = report.as_dict()
    result.update(metadata or {})
    result["preview"] = preview
    result["missing_codepoints"] = {token: missing_codepoints(token) for token in report.missing}
    atomic_write(output.with_suffix(output.suffix + ".report.json"),
                 json.dumps(result, ensure_ascii=False, indent=2).encode() + b"\n")
    return result
