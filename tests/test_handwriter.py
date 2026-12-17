import json
import re
import socket
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from zipfile import ZipFile

from handwriter.backends import Glyph, Stroke, VectorBackend
from handwriter.export import pressure_paths, render_document
from handwriter.hyphenation import russian_breaks
from handwriter.profiles import ProfileStore
from handwriter.render import Report, Settings, document_lines, layout
from handwriter.server import LocalServer


def sample(ident="stroke-a", offset=0):
    return {"id": ident, "strokes": [[[20, 182, 0, 0.2], [38 + offset, 118, 15, 0.7],
                                    [55, 182, 30, 0.35]]]}


class HandwriterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = ProfileStore(self.root)
        self.store.create("me")

    def capture(self, token, ident="stroke-a", offset=0):
        self.store.add_sample("me", token, sample(ident, offset))

    def test_profile_round_trip_and_retry(self):
        self.capture("ё")
        self.capture("ё", offset=12)
        self.capture("ё", "stroke-b")
        self.assertEqual(len(self.store.load("me")["samples"]["ё"]), 2)
        self.assertEqual(self.store.load("me")["samples"]["ё"][0], sample(offset=12))
        self.store.create("friend1")
        self.store.import_profile(self.store.load("me"), "friend2")
        self.assertEqual(self.store.names(), ["friend1", "friend2", "me"])
        self.capture("ст")
        self.assertNotIn("ст", self.store.load("friend2")["samples"])
        self.assertEqual(self.store.load("friend1")["samples"], {})
        with self.assertRaises(ValueError):
            self.store.import_profile(self.store.load("me"))

    def test_graphemes_and_real_combinations(self):
        for token in ("ст", "с", "т", "ё", "а\u0301"):
            self.capture(token)
        glyphs = list(VectorBackend(self.store.load("me")).shape("сте\u0308а\u0301!"))
        self.assertEqual([item.text for item in glyphs], ["ст", "е\u0308", "а\u0301", "!"])
        self.assertEqual([item.missing for item in glyphs], [False, False, False, True])

    def test_wrapping_preserves_text_and_reports_missing(self):
        for token in ("а", "б", "в", "ё"):
            self.capture(token)
        long_word = "а" * 350 + "🧪б"
        source = "абв е\u0308  " + long_word + " абв\x01"
        report = Report()
        settings = Settings(margin=(85, 90, 90, 90), size=9, paper="blank")
        pages = list(layout([(source, 0)], VectorBackend(self.store.load("me")), settings, report))
        positions = [position for page in pages for position in page.glyphs]
        self.assertGreater(report.pages, 1)
        self.assertEqual("".join(item.glyph.text for item in positions), source.replace(" ", ""))
        self.assertEqual(report.missing, {"🧪": 1, "\x01": 1})
        self.assertTrue(all(item.x + item.glyph.width * item.size <= 120.00001
                            for item in positions))

    @unittest.skipUnless(russian_breaks("генератор"), "requires macOS Russian hyphenation")
    def test_russian_hyphen_is_visible_and_is_not_source_text(self):
        class FixedWidth:
            word_gap = 1

            def shape(self, word):
                return (Glyph(char, 1) for char in word)

            def discretionary_hyphen(self):
                return Glyph("", 1, (Stroke(((0, -0.5), (0.8, -0.5)), 0.1),))

        report = Report()
        settings = Settings(margin=(17, 90, 17, 90), size=3, paper="blank")
        pages = list(layout([("слово генератор", 0)], FixedWidth(), settings, report))
        positions = pages[0].glyphs
        visible = ["-" if item.glyph.text == "" else item.glyph.text for item in positions]
        self.assertEqual("".join(visible), "словоге-нератор")
        self.assertEqual("".join(item.glyph.text for item in positions), "словогенератор")
        hyphen = positions[7]
        self.assertTrue(hyphen.glyph.strokes)
        self.assertLess(hyphen.baseline, positions[8].baseline)
        self.assertEqual(report.missing, {})

    def test_letter_width_ignores_remote_taps_and_canvas_offset(self):
        source = sample()
        clean = {"name": "test", "style": self.store.load("me")["style"],
                 "samples": {"а": [source]}}
        expected = next(VectorBackend(clean).shape("а"))
        moved = {"id": "moved", "strokes": [
            [[x + 120, y, t, pressure] for x, y, t, pressure in source["strokes"][0]],
            [[22, 36, 0, 0.3]], [[620, 252, 0, 0.3]],
        ]}
        clean["samples"]["а"] = [moved]
        actual = next(VectorBackend(clean).shape("а"))
        self.assertEqual(actual, expected)
        self.assertEqual(len(moved["strokes"]), 3)

    def test_letter_keeps_diacritics_and_punctuation_keeps_both_dots(self):
        from handwriter.profiles import QUICK

        self.assertTrue(set("•◦▪—–-:→←↑↓↔⇒") <= set(QUICK))
        self.store.add_sample("me", "ё", {"id": "e", "strokes": [
            [[65, 175, 0, None], [90, 130, 1, None], [120, 178, 2, None]],
            [[83, 101, 0, None]], [[104, 101, 0, None]], [[450, 54, 0, None]],
        ]})
        self.store.add_sample("me", ":", {"id": "colon", "strokes": [
            [[83, 101, 0, None]], [[83, 171, 0, None]],
        ]})
        glyphs = list(VectorBackend(self.store.load("me")).shape("ё:"))
        self.assertEqual([len(glyph.strokes) for glyph in glyphs], [3, 2])

    def test_letter_drops_single_spike_inside_continuous_stroke(self):
        points = [[x, 150, t, None] for t, x in enumerate((60, 64, 510, 68, 80))]
        self.store.add_sample("me", "а", {"id": "spike", "strokes": [points]})
        glyph = next(VectorBackend(self.store.load("me")).shape("а"))
        self.assertEqual(len(glyph.strokes[0].points), 4)
        self.assertLess(glyph.width, 1)

    def test_pressure_breaks_preserve_curves_and_deduplicate_variants(self):
        points = ((0, 0), (1, 1), (2, 1), (3, 0))
        groups = list(pressure_paths(points, (.06, .06, .08, .08)))
        self.assertEqual([width for width, _ in groups], [.06, .08])
        self.assertEqual(groups[0][1][-1][1][-2:], groups[1][1][0][1])
        self.capture("а")
        self.capture("а", "second", offset=12)
        backend = VectorBackend(self.store.load("me"))
        glyphs = list(backend.shape("аааа"))
        midpoints = [glyph.strokes[0].points[1] for glyph in glyphs]
        self.assertEqual(midpoints[0], midpoints[2])
        self.assertEqual(midpoints[1], midpoints[3])
        self.assertNotEqual(midpoints[0], midpoints[1])

    def test_deterministic_pdf_and_svg_preview(self):
        self.capture("а")
        self.capture("а", "second", offset=12)
        profile = self.store.load("me")
        lines = [("аааъ", 0)] * 100
        settings = Settings()
        first, second = [self.root / name for name in ("a.pdf", "b.pdf")]
        report = render_document(iter(lines), VectorBackend(profile, 42), settings, first)
        render_document(iter(lines), VectorBackend(profile, 42), settings, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertGreater(report["pages"], 1)
        self.assertEqual(report["missing_count"], 100)
        data = first.read_bytes()
        xref = int(re.search(rb"startxref\n(\d+)", data)[1])
        self.assertEqual(data[xref:xref + 4], b"xref")
        for length, start in [(int(match[1]), match.end()) for match in
                              re.finditer(rb"/Length (\d+) /Filter /FlateDecode >>\nstream\n", data)]:
            self.assertIn(b" RG", zlib.decompress(data[start:start + length]))
        preview = self.root / "preview.svg"
        result = render_document(iter(lines), VectorBackend(profile), settings, preview, preview=True)
        self.assertTrue(preview.read_text().endswith("</svg>\n"))
        self.assertEqual(result["pages"], 1)
        self.assertLess(result["missing_count"], 100)

    def test_docx_text_heading_and_table(self):
        docx = self.root / "a.docx"
        with ZipFile(docx, "w") as archive:
            archive.writestr("word/document.xml", """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body><w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>
            <w:r><w:t>План</w:t><w:tab/><w:t>1</w:t><w:br/><w:t>Строка</w:t></w:r></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Ячейка</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>""")
        self.assertEqual(list(document_lines(docx)), [("План\t1", 2), ("Строка", 2), ("Ячейка", 0)])

    def http(self, server, path, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        method = "POST" if payload is not None else "GET"
        request = (f"{method} {path} HTTP/1.0\r\nHost: localhost\r\n"
                   f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
        client, peer = socket.socketpair()
        with client, peer:
            client.sendall(request)
            client.shutdown(socket.SHUT_WR)
            server.finish_request(peer, ("127.0.0.1", 1))
            peer.shutdown(socket.SHUT_WR)
            response = client.makefile("rb").read()
        headers, result = response.split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), result

    def test_web_job_and_separate_profile_collections(self):
        self.capture("а")
        with LocalServer(("127.0.0.1", 0), self.store, bind_and_activate=False) as server:
            status, _ = self.http(server, "/api/create", {"name": "me", "collection": "diffusion"})
            self.assertEqual(status, 201)
            _, data = self.http(server, "/api/profile/me?collection=diffusion")
            self.assertEqual(json.loads(data)["samples"], {})
            self.assertIn("а", self.store.load("me")["samples"])
            status, data = self.http(server, "/api/generate", {"name": "me", "text": "аа!"})
            self.assertEqual(status, 202)
            route = "/api/jobs/" + json.loads(data)["id"]
            for _ in range(100):
                _, data = self.http(server, route)
                result = json.loads(data)
                if result["status"] != "running":
                    break
                time.sleep(0.01)
            self.assertEqual(result["status"], "done", result)
            self.assertEqual(result["missing"], {"!": 1})
            self.assertTrue(self.http(server, route + "/handwriting.pdf")[1].startswith(b"%PDF-"))
            self.assertIn(b"<svg", self.http(server, route + "/preview.svg")[1])

    def test_http_capture_import_preview(self):
        with LocalServer(("127.0.0.1", 0), self.store, bind_and_activate=False) as server:
            status, html = self.http(server, "/")
            self.assertEqual(status, 200)
            self.assertIn(b"<canvas", html)
            self.assertEqual(self.http(server, "/api/create", {"name": "friend1"})[0], 201)
            self.assertEqual(self.http(server, "/api/sample", {
                "name": "friend1", "token": "а", "sample": sample(),
            })[0], 200)
            _, data = self.http(server, "/api/profile/friend1")
            payload = json.loads(data)
            payload["import_as"] = "friend2"
            self.assertEqual(self.http(server, "/api/import", payload)[0], 201)
            status, data = self.http(server, "/api/preview", {"name": "friend2", "text": "аа🧪"})
            self.assertEqual(status, 200)
            preview = json.loads(data)
            self.assertIn("<path", preview["svg"])
            self.assertEqual(preview["missing"], {"🧪": 1})


if __name__ == "__main__":
    unittest.main()
