import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from handwriter.diffusion import DiffusionBackend, RasterWord


class DiffusionAdapterTest(unittest.TestCase):
    def test_failed_mps_attempt_retries_on_cpu_and_caches_by_device(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = DiffusionBackend(
                {"name": "me", "style": {"word_gap": 0.55}}, 7, "mps", Path(directory)
            )
            backend.version = "test-model"
            backend.device = "mps"
            backend.torch = MagicMock()
            backend.torch.mps.empty_cache.side_effect = RuntimeError("MPS unavailable")
            backend.Image = MagicMock()
            mps_path = backend._cache_path("перо")
            generated = MagicMock()
            generated.save.side_effect = lambda stream, **_: stream.write(b"test-png")
            decoded = backend.Image.open.return_value.__enter__.return_value.convert.return_value
            decoded.width, decoded.height = 2, 1
            decoded.tobytes.return_value = b"\x00\xff"
            with patch.object(backend, "_sample", side_effect=[RuntimeError("OOM"), generated]) as sample:
                expected = RasterWord(2, 1, b"\x00\xff", b"test-png")
                self.assertEqual(backend._word("перо"), expected)
                self.assertEqual(backend.device, "cpu")
                self.assertFalse(mps_path.exists())
                self.assertTrue(backend._cache_path("перо").exists())
                self.assertEqual(backend._word("перо"), expected)
                self.assertEqual(sample.call_count, 2)

    def test_shape_keeps_unsupported_text_and_long_words_intact(self):
        backend = DiffusionBackend({"name": "me", "style": {"word_gap": 0.55}}, 0, "cpu", None)
        backend.vocabulary = {"п", "ё"}
        source = "е\u0308" + "п" * 17 + "🙂п"
        with patch.object(backend, "_word", return_value=RasterWord(2, 1, b"\x00\xff", b"")) as word:
            glyphs = list(backend.shape(source))
        self.assertEqual("".join(glyph.text for glyph in glyphs), source)
        self.assertEqual([glyph.text for glyph in glyphs if glyph.missing], ["🙂"])
        self.assertEqual([call.args[0] for call in word.call_args_list],
                         ["ё" + "п" * 14, "п" * 3, "п"])
