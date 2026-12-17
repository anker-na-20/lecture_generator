"""Isolated worker for a single web generation job."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .backends import VectorBackend
from .diffusion import DiffusionBackend, model_paths, model_slot
from .export import render_document
from .profiles import ProfileStore, atomic_write
from .render import Settings, text_lines


def generate(data, folder):
    home = Path(data["home"])
    neural = data["backend"] == "diffusion"
    store = ProfileStore(home / "neural" if neural else home)
    name = data["name"]
    if neural and not name:
        profile = {"name": "ready", "style": {"word_gap": 0.55}}
    else:
        profile = store.load(name)
    seed = data["seed"]
    settings = Settings(**data["settings"])
    with model_slot(home) if neural else nullcontext():
        if neural:
            root, baseline = model_paths()
            ready = root / "checkpoints/v9_fp16.pt"
            backend = DiffusionBackend(profile, seed, "auto", store.root.parent / "word-cache",
                                       base=not name, pretrained=ready if ready.is_file() else baseline)
            backend._configure()
        else:
            backend = VectorBackend(profile, seed, width_variation=settings.width_variation,
                                    height_variation=settings.height_variation,
                                    line_variation=settings.line_variation)

        def lines():
            return text_lines(data["text"].split("\n"), markdown=True)

        report = render_document(lines(), backend, settings, folder / "handwriting.pdf",
                               metadata={"style": backend.style if neural else "personal",
                                         "profile": name, "backend": data["backend"]},
                               first_svg=folder / "preview.svg")
        if neural:
            report["device"] = backend.device
        return report



def main(folder):
    folder = Path(folder)
    try:
        request = json.loads((folder / "request.json").read_text())
        report = generate(request, folder)
        result = {"status": "done", **report}
    except Exception as error:
        result = {"status": "error", "error": str(error)}
    atomic_write(folder / "result.json", json.dumps(result, ensure_ascii=False).encode())


if __name__ == "__main__":
    main(sys.argv[1])
