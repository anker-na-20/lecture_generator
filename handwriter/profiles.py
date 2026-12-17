"""Versioned profile storage shared by capture and CLI."""
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import fcntl

LOWER = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
DIGITS = "0123456789"
PUNCTUATION = ".,!?;:—–-«»()[]\"'…№/+=%„“”"
PAIRS = "ст но то на ен ов ни ра ко ро по пр ве ал ер ос ли ре го от тр ся ть нн ого ени".split()
QUICK = list(LOWER + LOWER.upper() + DIGITS + ".,!?;:—–-«»()•◦▪→←↑↓↔⇒")
FULL = list(dict.fromkeys(QUICK + PAIRS + list(PUNCTUATION + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")))
TRAINING_WORDS = (
    "лекция рукопись тетрадь пример задача решение уроки русский общий знание "
    "школа чернила карандаш запись страница абзац пробел буквы слово текст "
    "число цифра память мысль смысл листок таблица рисунок чертёж вычисление "
    "скорость движение время начало конец точка вопрос ответ проверка вывод "
    "правило упражнение внимание практика каждый новое вместе работа сегодня завтра "
    "Привет Москва Россия Слово Текст Лекция Запись Вопрос Ответ Пример "
    "пишем читаем объяснение наблюдение результат положение сообщение значение "
    "Это это как для или ещё мир три два всё".split()
)
MAX_BYTES = 32 * 1024 * 1024
MAX_VARIANTS = 32
DEFAULT_STYLE = {"letter_gap": 0.10, "word_gap": 0.55, "slant": 0.0}


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def read_json(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Файл профиля превышает 32 МиБ")
    return json.loads(data)


def validate_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,48}", name):
        raise ValueError("Имя профиля: от 1 до 48 букв, цифр, дефисов или подчёркиваний")
    return name


def number(value, lo, hi):
    if type(value) not in (int, float) or not lo <= value <= hi:
        raise ValueError(f"Число должно быть в диапазоне [{lo}, {hi}]")
    return value


def validate_sample(sample):
    if not isinstance(sample, dict):
        raise ValueError("Некорректный образец")
    ident = sample.get("id")
    if not isinstance(ident, str) or not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", ident):
        raise ValueError("Некорректный ID образца")
    strokes = sample.get("strokes")
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= 64:
        raise ValueError("Запишите от 1 до 64 штрихов")
    count = 0
    for stroke in strokes:
        if not isinstance(stroke, list) or not stroke:
            raise ValueError("Пустой штрих")
        count += len(stroke)
        if count > 12000:
            raise ValueError("Слишком много точек в образце")
        previous_time = 0
        for point in stroke:
            if not isinstance(point, list) or len(point) != 4:
                raise ValueError("Ожидается точка [x, y, время, нажим]")
            x, y, timestamp, pressure = point
            number(x, 0, 640)
            number(y, 0, 280)
            number(timestamp, previous_time, 1e12)
            previous_time = timestamp
            if pressure is not None:
                number(pressure, 0, 1)
    return {"id": ident, "strokes": strokes}


def validate_token(token):
    if not isinstance(token, str) or not 1 <= len(token) <= 15 or any(
        ch.isspace() or not ch.isprintable() for ch in token
    ):
        raise ValueError("Образец должен содержать 1–15 печатных символов без пробелов")
    return token


class ProfileStore:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("HANDWRITER_HOME", ".handwriter")) / "profiles"

    def path(self, name):
        return self.root / (validate_name(name) + ".json")

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def names(self):
        return sorted(path.stem for path in self.root.glob("*.json"))

    def load(self, name):
        return read_json(self.path(name))

    def _save(self, profile):
        data = json.dumps(profile, ensure_ascii=False, separators=(",", ":")).encode()
        if len(data) > MAX_BYTES:
            raise ValueError("Профиль превышает 32 МиБ")
        atomic_write(self.path(profile["name"]), data)

    def create(self, name):
        validate_name(name)
        return self.import_profile({"schema": 1, "name": name, "samples": {}})

    def import_profile(self, payload, name=None):
        if not isinstance(payload, dict) or type(payload.get("schema")) is not int or payload["schema"] != 1:
            raise ValueError("Поддерживается схема профиля 1")
        target = validate_name(name if name is not None else payload.get("name"))
        samples = payload.get("samples")
        if not isinstance(samples, dict) or len(samples) > 2048:
            raise ValueError("Некорректный набор образцов")
        clean = {}
        for token, variants in samples.items():
            validate_token(token)
            if not isinstance(variants, list) or not 1 <= len(variants) <= MAX_VARIANTS:
                raise ValueError("Некорректное число вариантов")
            clean[token] = [validate_sample(sample) for sample in variants]
            if len({sample["id"] for sample in clean[token]}) != len(variants):
                raise ValueError("Дублирующиеся ID образцов")
        style = self.validate_style(payload.get("style", {}))
        profile = {"schema": 1, "name": target, "style": style, "samples": clean}
        with self.locked():
            if self.path(target).exists():
                raise ValueError(f"Профиль уже существует: {target}")
            self._save(profile)
        return profile

    @staticmethod
    def validate_style(style):
        if not isinstance(style, dict):
            raise ValueError("Некорректные настройки почерка")
        return {
            "letter_gap": number(style.get("letter_gap", DEFAULT_STYLE["letter_gap"]), 0, 1),
            "word_gap": number(style.get("word_gap", DEFAULT_STYLE["word_gap"]), 0.1, 3),
            "slant": number(style.get("slant", DEFAULT_STYLE["slant"]), -0.5, 0.5),
        }

    def set_style(self, name, style):
        with self.locked():
            profile = self.load(name)
            profile["style"] = self.validate_style(style)
            self._save(profile)

    def add_sample(self, name, token, sample):
        validate_token(token)
        sample = validate_sample(sample)
        with self.locked():
            profile = self.load(name)
            variants = profile["samples"].setdefault(token, [])
            for i, previous in enumerate(variants):
                if previous["id"] == sample["id"]:
                    variants[i] = sample
                    break
            else:
                if len(variants) >= MAX_VARIANTS:
                    raise ValueError("Для символа уже записано 32 варианта")
                variants.append(sample)
            self._save(profile)
            return len(variants)
