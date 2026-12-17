"""Warm-start fine-tuning on naturally written, labelled words."""
import math
import random
import re
import unicodedata

from .diffusion import DiffusionBackend, model_slot, personal_checkpoint
from .export import staged_file
from .profiles import TRAINING_WORDS

SHORT_WORDS = {word.lower() for word in TRAINING_WORDS if len(word) == 3}


def word_dataset(profile, vocabulary):
    groups = {}
    for label, samples in profile["samples"].items():
        word = unicodedata.normalize("NFC", label)
        key = word.lower().rstrip(".!?,")
        if not re.fullmatch(r"[А-Яа-яЁё]{3,15}[.!?,]?", word) or len(word) > 15 or not set(word) <= vocabulary:
            continue
        if len(key) >= 4 or key in SHORT_WORDS:
            groups.setdefault(key, []).extend((word, sample) for sample in samples)
    return groups


def rasterize(sample, image_module):
    from PIL import ImageDraw

    pad = image_module.new("L", (640, 280), 255)
    draw = ImageDraw.Draw(pad)
    for stroke in sample["strokes"]:
        points = [(x, y) for x, y, _, _ in stroke]
        pressures = [pressure for _, _, _, pressure in stroke if pressure is not None]
        width = round(4 + 3 * sum(pressures) / len(pressures)) if pressures else 5
        draw.line(points, fill=0, width=width, joint="curve")
        radius = width / 2
        for x, y in (points[0], points[-1]):
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=0)
    bounds = pad.point(lambda p: 255 - p).getbbox()
    ink = pad.crop(bounds)
    scale = min(44 / ink.height, 286 / ink.width)
    return ink.resize((max(1, round(ink.width * scale)), max(1, round(ink.height * scale))),
                      image_module.Resampling.LANCZOS)


def encode_rows(rows, backend):
    import numpy as np

    module, torch = backend.upstream, backend.torch
    result = []
    for word, sample in rows:
        target, width = module.canvas(rasterize(sample, backend.Image))
        pixels = np.asarray(target, dtype=np.float32) / 127.5 - 1
        condition = np.asarray(module.render_content(word, width), dtype=np.float32) / 127.5 - 1
        result.append((torch.from_numpy(pixels).unsqueeze(0),
                       torch.from_numpy(condition).unsqueeze(0), torch.tensor(module.encode(word))))
    return result


def loss_for(rows, backend, classifier_dropout):
    torch, module = backend.torch, backend.upstream
    target, content, ids = (torch.stack(items).to(backend.device) for items in zip(*rows))
    if classifier_dropout:
        keep = torch.rand(len(rows), device=backend.device) >= 0.1
        content = content * keep[:, None, None, None]
        ids = ids * keep[:, None]
    noise = torch.randn_like(target)
    t = torch.randint(0, module.T, (len(rows),), device=backend.device)
    prediction = backend.model(module.qsample(target, t, noise), content, ids, t)
    return torch.nn.functional.mse_loss(prediction, noise)


def train_command(args, store):
    if not 1 <= args.steps <= 10000 or not 1 <= args.batch_size <= 8:
        raise ValueError("Шаги: 1–10000. Размер batch: 1–8.")
    lock_home = store.root.parent
    if args.collection == "neural":
        store = type(store)(lock_home / "neural")
    profile = store.load(args.profile)
    home = store.root.parent
    with model_slot(lock_home):
        backend = DiffusionBackend(profile, args.seed, args.device, home / "word-cache", base=True)
        backend._configure()
        groups = word_dataset(profile, backend.vocabulary)
        count = sum(map(len, groups.values()))
        if len(groups) < 12:
            raise ValueError(f"Записано {len(groups)} разных слов. Нужны хотя бы 12. "
                             "Откройте сервер и выберите «Слова для нейросети».")
        if args.device == "mps" and backend.device != "mps":
            raise ValueError("MPS недоступен для обучения. Используйте --device cpu для проверки.")
        rng = random.Random(args.seed)
        labels = sorted(groups)
        rng.shuffle(labels)
        held_out = labels[:max(2, len(labels) // 8)]
        rows = [row for label in labels[len(held_out):] for row in groups[label]]
        print(f"{backend.device} · {count} записей · {len(rows)} обучающих · "
              f"контрольные слова: {', '.join(held_out)}", flush=True)
        torch = backend.torch
        torch.manual_seed(args.seed % (2**63))
        backend._load()
        train_rows = encode_rows(rows, backend)
        batch_size = min(args.batch_size, len(train_rows))
        optimizer = torch.optim.AdamW(backend.model.parameters(), lr=1e-5)
        backend.model.train()
        for step in range(1, args.steps + 1):
            batch = rng.sample(train_rows, batch_size)
            while True:
                optimizer.zero_grad(set_to_none=True)
                oom = False
                try:
                    loss = loss_for(batch, backend, classifier_dropout=True)
                    loss.backward()
                except RuntimeError as error:
                    if batch_size == 1 or "out of memory" not in str(error).lower():
                        raise
                    oom = True
                if not oom:
                    break
                optimizer.zero_grad(set_to_none=True)
                batch_size = max(1, batch_size // 2)
                batch = batch[:batch_size]
                if backend.device == "mps":
                    torch.mps.empty_cache()
                print(f"Размер batch уменьшен до {batch_size}", flush=True)
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Обучение остановлено: loss не является конечным числом")
            torch.nn.utils.clip_grad_norm_(backend.model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 25 == 0 or step == args.steps:
                print(f"{step}/{args.steps} · loss {value:.4f}", flush=True)

        path = personal_checkpoint(home, profile["name"])
        state = {key: tensor.detach().cpu().half() for key, tensor in backend.model.state_dict().items()}
        with staged_file(path) as stream:
            torch.save({"e": state, "chars": backend.charset, "step": args.steps,
                        "handwriter_profile": profile["name"], "held_out": held_out}, stream)
        print(f"Персональные веса: {path}", flush=True)
    return 0


def register_training(commands):
    train = commands.add_parser("train", help="дообучить модель на целых словах профиля")
    train.add_argument("--profile", required=True)
    train.add_argument("--collection", choices=("legacy", "neural"), default="legacy")
    train.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--steps", type=int, default=600)
    train.add_argument("--batch-size", type=int, default=2)
    train.set_defaults(handler=train_command)
