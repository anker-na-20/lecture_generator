"""Handwriter command line entry points."""
import argparse
import importlib.util
import json
import os
import platform
import re
import signal
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from .backends import VectorBackend
from .export import render_document
from .profiles import ProfileStore, atomic_write, read_json, validate_name
from .render import FORMATS, Settings, document_lines
from .server import serve


def profile_options(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--profile")
    group.add_argument("--profiles", help="Имена профилей через запятую")


def render_options(parser):
    profile_options(parser)
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--format", choices=("pdf", "svg"))
    parser.add_argument("--paper", choices=("grid", "dotted", "lined", "blank"), default="grid")
    parser.add_argument("--margin", default="17,18,17,18", help="мм: одно значение или верх,право,низ,лево")
    parser.add_argument("--size", type=float, default=3.1, help="высота строчных букв в мм")
    parser.add_argument("--leading", type=float, default=8.0, help="минимальный межстрочный шаг в мм")
    parser.add_argument("--paper-color", default="#ffffff")
    parser.add_argument("--rule-color", default="#cdd9e9")
    parser.add_argument("--color", default="#223b78", help="цвет в формате #RRGGBB")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--collection", choices=("legacy", "neural"), default="legacy")
    parser.add_argument("--base", action="store_true", help="базовые веса diffusion для сравнения")
    parser.add_argument("--backend", choices=("vector", "diffusion"), default="vector")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--strict", action="store_true", help="код 2 при наличии пропущенных образцов")


def parser_for_cli():
    parser = argparse.ArgumentParser(prog="handwriter", description="Локальный генератор рукописных конспектов")
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="запустить сбор образцов")
    server.add_argument("--host", default="0.0.0.0")
    server.add_argument("--port", type=int, default=8765)
    plural = commands.add_parser("profiles")
    plural.add_subparsers(dest="action", required=True).add_parser("list")
    profiles = commands.add_parser("profile")
    actions = profiles.add_subparsers(dest="action", required=True)
    actions.add_parser("create").add_argument("name")
    export = actions.add_parser("export")
    export.add_argument("name")
    export.add_argument("output", type=Path)
    import_ = actions.add_parser("import")
    import_.add_argument("input", type=Path)
    import_.add_argument("--name")
    for command in ("render", "batch"):
        child = commands.add_parser(command)
        child.add_argument("input", type=Path)
        render_options(child)
        if command == "render":
            child.add_argument("--preview", action="store_true", help="одна страница SVG")
        else:
            child.add_argument("--recursive", action="store_true")
    commands.add_parser("doctor", help="окружение, память и доступность нейросети")
    from .diffusion import register_commands

    register_commands(commands)
    return parser


def _settings(args):
    margins = tuple(float(edge.strip()) for edge in args.margin.split(","))
    if len(margins) == 1:
        margins *= 4
    return Settings(margins, args.size, args.leading, args.paper, args.color, args.paper_color, args.rule_color)


def _sources(args):
    if args.command == "render":
        if args.input.suffix.lower() not in FORMATS:
            raise ValueError(f"Неподдерживаемый входной формат: {args.input}")
        return [args.input]
    if not args.input.is_dir():
        raise ValueError(f"Входная директория не найдена: {args.input}")
    paths = args.input.rglob("*") if args.recursive else args.input.iterdir()
    result = sorted(path for path in paths if path.is_file() and path.suffix.lower() in FORMATS)
    if not result:
        raise ValueError("В директории нет файлов TXT, Markdown или DOCX")
    return result


def _output_path(args, source, profile, multiple, ext):
    if args.command == "render" and args.output and args.output.suffix.lower() in {".pdf", ".svg"}:
        if multiple:
            raise ValueError("Для нескольких профилей укажите выходную директорию")
        if args.output.suffix.lower() != "." + ext:
            raise ValueError("Расширение выходного файла противоречит формату")
        return args.output
    root = args.output or Path("output")
    if multiple or args.command == "batch" or args.output is None:
        root /= profile
    relative = source.relative_to(args.input) if args.command == "batch" else Path(source.name)
    filename = relative.name if args.command == "batch" else relative.stem
    if getattr(args, "preview", False):
        filename += ".preview"
    return root / relative.parent / (filename + "." + ext)


def run_render(args, store):
    preview = getattr(args, "preview", False)
    if preview and args.format == "pdf":
        raise ValueError("Предпросмотр доступен в SVG")
    supplied_ext = args.output.suffix.lower().lstrip(".") if args.output else ""
    ext = args.format or ("svg" if preview else supplied_ext
                         if args.command == "render" and supplied_ext in {"pdf", "svg"} else "pdf")
    names = list(dict.fromkeys(validate_name(name.strip()) for name in
                               ([args.profile] if args.profile is not None else args.profiles.split(","))))
    sources = _sources(args)
    settings = _settings(args)
    lock_home = store.root.parent
    if args.collection == "neural":
        if args.backend != "diffusion":
            raise ValueError("Коллекция neural предназначена для diffusion")
        store = ProfileStore(lock_home / "neural")
    if args.backend == "diffusion":
        from .diffusion import model_slot

        slot = model_slot(lock_home)
    else:
        slot = nullcontext()
    with slot:
        return _render_sources(args, store, names, sources, settings, ext, preview)


def _render_sources(args, store, names, sources, settings, ext, preview):
    failures = 0
    missing = False
    input_paths = {source.resolve() for source in sources}
    for name in names:
        try:
            profile = store.load(name)
        except (OSError, ValueError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failures += 1
            continue
        if args.backend == "diffusion":
            from .diffusion import DiffusionBackend

            backend = DiffusionBackend(profile, args.seed, args.device, store.root.parent / "word-cache", base=args.base)
            if backend.style == "pretrained":
                print(f"{name}: Diffusion использует предобученный стиль.", file=sys.stderr)
        else:
            backend = None
        for source in sources:
            try:
                path = _output_path(args, source, name, len(names) > 1, ext)
                if path.resolve() in input_paths:
                    raise ValueError("Выходной путь совпадает с входным файлом")
                report = render_document(
                    document_lines(source), backend or VectorBackend(profile, args.seed), settings, path,
                    preview, {"profile": name, "seed": args.seed, "backend": args.backend,
                              "style": backend.style if backend else "personal", "source": str(source)},
                )
                missing |= bool(report["missing"])
                print(f"{path} · {report['pages']} стр. · без образца: {report['missing_count']}")
                if report["missing"]:
                    print(f"  Отчёт {path}.report.json")
            except (OSError, ValueError, KeyError, BadZipFile, ParseError, ImportError, RuntimeError) as error:
                print(f"{name} / {source}: {error}", file=sys.stderr)
                failures += 1
        del backend
    return 1 if failures else 2 if args.strict and missing else 0


def _memory():
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return f"{pages * size / 1024**3:.1f} ГиБ"
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "darwin":
        result = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True,
                                text=True, timeout=10, check=False)
        match = re.search(r"Memory:\s*(.*)", result.stdout)
        if match:
            return match[1]
    return "не определено"


def doctor(store):
    from .diffusion import model_status

    print(f"Python {platform.python_version()} · {platform.system()} {platform.machine()}")
    print(f"Физическая память: {_memory()}")
    if sys.platform == "darwin":
        stats = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True,
                               timeout=5, check=False)
        available = re.search(r"memory free percentage: (\d+)%", stats.stdout)
        if available:
            print(f"Свободная память по оценке macOS: {available[1]}%")
    print(f"Профили: {store.root.resolve()} · {len(store.names())}")
    print("VectorBackend: готов · один процесс")
    print("DiffusionBackend: " + model_status())
    if importlib.util.find_spec("torch"):
        try:
            import torch
            print(f"PyTorch {torch.__version__} · MPS built={torch.backends.mps.is_built()}, "
                  f"available={torch.backends.mps.is_available()}")
        except (ImportError, OSError, RuntimeError) as error:
            print(f"PyTorch не загрузился: {error}")
    else:
        print("PyTorch отсутствует в текущем окружении")
    return 0


def _terminate(_signum, _frame):
    raise KeyboardInterrupt


def main():
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        return _main()
    finally:
        signal.signal(signal.SIGTERM, previous)


def _main():
    parser = parser_for_cli()
    args = parser.parse_args()
    store = ProfileStore()
    try:
        if args.command == "serve":
            serve(store, args.host, args.port)
        elif args.command == "profiles":
            for name in store.names():
                print(name)
        elif args.command == "profile":
            if args.action == "create":
                print(store.create(args.name)["name"])
            elif args.action == "import":
                print(store.import_profile(read_json(args.input), args.name)["name"])
            elif args.action == "export":
                data = json.dumps(store.load(args.name), ensure_ascii=False, separators=(",", ":")).encode()
                atomic_write(args.output, data + b"\n")
                print(args.output)
        elif args.command in {"render", "batch"}:
            return run_render(args, store)
        elif args.command == "doctor":
            return doctor(store)
        else:
            return args.handler(args, store)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Handwriter: {error}", file=sys.stderr)
        return 1
    return 0
