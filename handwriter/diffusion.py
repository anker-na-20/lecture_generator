"""Experimental adapter for the upstream Levos06 Russian model."""
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import sys
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .backends import Glyph, graphemes
from .profiles import atomic_write


@dataclass(frozen=True)
class RasterWord:
    width: int
    height: int
    gray: bytes
    png: bytes


def model_paths():
    root = Path(os.environ.get("HANDWRITER_DIFFUSION_REPO", "models/handwriting-diffusion")).resolve()
    checkpoint = Path(os.environ.get("HANDWRITER_DIFFUSION_CHECKPOINT",
                                    str(root / "checkpoints" / "v9pre_fp16.pt"))).resolve()
    return root, checkpoint


def personal_checkpoint(home, name):
    from .profiles import validate_name

    return home / "checkpoints" / (validate_name(name) + ".pt")


def model_assets_present():
    root, checkpoint = model_paths()
    return all(path.is_file() for path in (root / "src/train.py", root / "src/charset.json", checkpoint))


def model_status():
    root, checkpoint = model_paths()
    files = (root / "src/train.py", root / "src/charset.json", checkpoint)
    missing = [str(file) for file in files if not file.is_file()]
    for module in ("torch", "numpy", "PIL"):
        if importlib.util.find_spec(module) is None:
            missing.append(module)
    return ("экспериментальный · отсутствуют " + ", ".join(missing) if missing else
            "экспериментальный · файлы найдены, результат проверьте через diffusion-word")


@contextmanager
def model_slot(home):
    home.mkdir(parents=True, exist_ok=True)
    with (home / ".diffusion.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("В этом каталоге уже работает процесс diffusion") from error
        yield


class DiffusionBackend:
    """Word generation with a base or profile-specific checkpoint."""

    def __init__(self, profile, seed, device, cache, base=False, pretrained=None):
        self.profile = profile["name"]
        self.word_gap = profile["style"]["word_gap"]
        self.seed = seed
        self.requested_device = device
        self.cache = cache
        self.pretrained = pretrained
        candidate = personal_checkpoint(cache.parent, self.profile) if cache is not None else None
        self.personal = candidate if candidate is not None and candidate.is_file() and not base else None
        self.style = "personalized" if self.personal else "pretrained"
        self.model = None
        self.upstream = None

    def _configure(self):
        root, checkpoint = model_paths()
        checkpoint = self.personal or self.pretrained or checkpoint
        source = root / "src/train.py"
        charset = root / "src/charset.json"
        for path in (source, charset, checkpoint):
            if not path.is_file():
                raise ValueError(f"Diffusion недоступен: отсутствует {path}")
        if self.requested_device != "cpu":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from PIL import Image

        self.torch = torch
        self.Image = Image
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.device = "mps" if (self.requested_device != "cpu" and
                                torch.backends.mps.is_available()) else "cpu"
        if self.requested_device == "mps" and self.device == "cpu":
            print("Diffusion: MPS недоступен, используется CPU.", file=sys.stderr)
        digest = hashlib.sha256(b"handwriter-diffusion-v1")
        for path in (source, charset, checkpoint):
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        self.version = digest.hexdigest()
        self.checkpoint = checkpoint
        self.source = source
        self.charset = json.loads(charset.read_text(encoding="utf-8"))
        self.vocabulary = set(self.charset)

    def _load(self):
        spec = importlib.util.spec_from_file_location("handwriter_upstream_v9", self.source)
        module = importlib.util.module_from_spec(spec)
        # Upstream creates run directories during import.
        project = os.environ.get("PROJ")
        run = os.environ.get("HW_RUN")
        dataset = os.environ.get("HW_DS")
        os.environ.update(PROJ=str(self.cache.parent.resolve()), HW_RUN="inference", HW_DS="handwriter-inference")
        try:
            spec.loader.exec_module(module)
        finally:
            for key, value in (("PROJ", project), ("HW_RUN", run), ("HW_DS", dataset)):
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        state = self.torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if self.personal and state.get("handwriter_profile") != self.profile:
            raise ValueError("Персональный checkpoint записан для другого профиля")
        if "chars" in state and list(state["chars"]) != self.charset:
            raise ValueError("Словарь checkpoint отличается от src/charset.json")
        model = module.UNet().eval()
        model.load_state_dict(state.get("e", state))
        self.upstream = module
        self.model = model
        self._to(self.device)

    def _to(self, device):
        self.device = device
        self.upstream.dev = device
        self.model.to(device)
        for name in ("betas", "alpha", "abar"):
            setattr(self.upstream, name, getattr(self.upstream, name).to(device))

    def _cache_path(self, word):
        key = json.dumps([self.profile, self.version, word, self.seed, self.device],
                         ensure_ascii=False).encode()
        return self.cache / (hashlib.sha256(key).hexdigest() + ".png")

    def _sample(self, word):
        if self.model is None:
            self._load()
        torch = self.torch
        torch.manual_seed(self.seed % (2**63))
        if self.device == "mps":
            torch.mps.manual_seed(self.seed % (2**63))
        result = self.upstream.sample(self.model, [word])[0, 0]
        image = self.Image.fromarray(result).convert("L")
        bounds = image.point(lambda value: 255 if value < 155 else 0).getbbox()
        if not bounds:
            raise ValueError(f"Модель вернула пустое изображение для «{word}»")
        return image.crop(bounds)

    def _word(self, word):
        path = self._cache_path(word)
        if not path.is_file():
            fallback = False
            try:
                image = self._sample(word)
            except (RuntimeError, NotImplementedError, MemoryError):
                if self.device != "mps":
                    raise
                fallback = True
            if fallback:
                print("Diffusion: ошибка MPS, повтор на CPU. Размер batch уже равен 1.", file=sys.stderr)
                if self.upstream is not None and self.model is not None:
                    self._to("cpu")
                else:
                    self.device = "cpu"
                try:
                    self.torch.mps.empty_cache()
                except RuntimeError:
                    # The runtime may already be unusable after the original MPS error.
                    pass
                return self._word(word)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            atomic_write(path, buffer.getvalue())
        png = path.read_bytes()
        with self.Image.open(io.BytesIO(png)) as image:
            gray = image.convert("L")
            return RasterWord(gray.width, gray.height, gray.tobytes(), png)

    def shape(self, word):
        if self.upstream is None and not hasattr(self, "vocabulary"):
            self._configure()
        buffer = []
        length = 0
        for unit in graphemes(word):
            form = unicodedata.normalize("NFC", unit)
            supported = all(char in self.vocabulary for char in form)
            if buffer and (not supported or length + len(form) > 15):
                yield self._glyph("".join(buffer))
                buffer.clear()
                length = 0
            if supported and len(form) <= 15:
                buffer.append(unit)
                length += len(form)
            else:
                yield Glyph(unit, 0.76, missing=True)
        if buffer:
            yield self._glyph("".join(buffer))

    def _glyph(self, source):
        image = self._word(unicodedata.normalize("NFC", source))
        return Glyph(source, image.width / image.height + 0.10, image=image)


def word_command(args, store):
    if not args.word or any(char.isspace() for char in args.word):
        raise ValueError("Укажите одно слово без пробелов")
    if args.output.suffix.lower() != ".png":
        raise ValueError("Выходной файл должен иметь расширение .png")
    from .profiles import ProfileStore

    lock_home = store.root.parent
    if args.collection == "neural":
        store = ProfileStore(lock_home / "neural")
    profile = store.load(args.profile)
    with model_slot(lock_home):
        backend = DiffusionBackend(profile, args.seed, args.device, store.root.parent / "word-cache", base=args.base)
        backend._configure()
        form = unicodedata.normalize("NFC", args.word)
        if not (1 <= len(form) <= 15) or any(char not in backend.vocabulary for char in form):
            raise ValueError("Укажите слово длиной до 15 символов из словаря модели")
        image = backend._word(form)
        atomic_write(args.output, image.png)
        print(f"{args.output} · {backend.device} · {backend.style}")
    return 0


def register_commands(commands):
    word = commands.add_parser("diffusion-word", help="экспериментальный PNG слова в стиле модели")
    word.add_argument("word")
    word.add_argument("--profile", required=True)
    word.add_argument("--seed", type=int, default=0)
    word.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    word.add_argument("--output", "-o", type=Path, default=Path("word.png"))
    word.add_argument("--collection", choices=("legacy", "neural"), default="legacy")
    word.add_argument("--base", action="store_true", help="использовать базовые веса для сравнения")
    word.set_defaults(handler=word_command)
    if model_assets_present():
        from .training import register_training

        register_training(commands)
