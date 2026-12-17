"""Local HTTP API for tablet capture and single-page preview."""
import json
import signal
import socket
import shutil
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .backends import VectorBackend
from .export import svg_page
from .profiles import FULL, MAX_BYTES, PAIRS, QUICK, TRAINING_WORDS, ProfileStore
from .render import Report, Settings, layout, text_lines
from .web_jobs import WebJobs


class LocalServer(HTTPServer):
    def __init__(self, address, store, bind_and_activate=True):
        self.store = store
        self.neural = ProfileStore(store.root.parent / "neural")
        super().__init__(address, Handler, bind_and_activate)
        self.jobs = WebJobs()

    def server_close(self):
        if hasattr(self, "jobs"):
            self.jobs.close()
        super().server_close()

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(20)
        return connection, address


ASSETS = Path(__file__).parent


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200, mime="application/json; charset=utf-8"):
        body = (json.dumps(value, ensure_ascii=False).encode() if
                mime.startswith("application/json") else value)
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def collection(self, name):
        if name == "vector":
            return self.server.store
        if name == "diffusion":
            return self.server.neural
        raise ValueError("Неизвестная коллекция профилей")

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        files = {
            "/": ("capture.html", "text/html; charset=utf-8"),
            "/capture.js": ("capture.js", "text/javascript; charset=utf-8"),
            "/capture.css": ("capture.css", "text/css; charset=utf-8"),
        }
        try:
            if path in files:
                filename, mime = files[path]
                self.reply((ASSETS / filename).read_bytes(), mime=mime)
            elif path == "/api/profiles":
                self.reply({"profiles": self.server.store.names(), "neural": self.server.neural.names(), "quick": QUICK, "full": FULL, "pairs": PAIRS, "words": TRAINING_WORDS})
            elif path.startswith("/api/profile/"):
                store = self.collection(parse_qs(url.query).get("collection", ["vector"])[0])
                self.reply(store.load(unquote(path.removeprefix("/api/profile/"))))
            elif path.startswith("/api/jobs/"):
                self.job_response(path.removeprefix("/api/jobs/"))
            else:
                self.reply({"error": "Страница не найдена"}, 404)
        except FileNotFoundError:
            self.reply({"error": "Профиль не найден"}, 404)
        except ValueError as error:
            self.reply({"error": str(error)}, 400)

    def do_POST(self):
        # Browser requests from other origins cannot submit JSON to this API.
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.reply({"error": "Другой источник запроса"}, 403)
            return
        if self.headers.get_content_type() != "application/json":
            self.reply({"error": "Ожидается application/json"}, 415)
            return
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = MAX_BYTES if path == "/api/import" else 2 * 1024 * 1024
            if not 0 < length <= limit:
                self.reply({"error": "Недопустимый размер запроса"}, 413)
                return
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Ожидается JSON-объект")
            store = self.collection(data.get("collection", "vector"))
            if path == "/api/generate":
                self.start_job(data)
            elif path == "/api/cancel":
                self.server.jobs.cancel(data["id"])
                self.reply({"cancelled": True})
            elif path == "/api/create":
                self.reply(store.create(data["name"]), 201)
            elif path == "/api/import":
                self.reply(store.import_profile(data, data.get("import_as")), 201)
            elif path == "/api/sample":
                count = store.add_sample(data["name"], data["token"], data["sample"])
                self.reply({"count": count})
            elif path == "/api/style":
                store.set_style(data["name"], data["style"])
                self.reply({"saved": True})
            elif path == "/api/preview":
                self.preview(data)
            else:
                self.reply({"error": "Страница не найдена"}, 404)
        except FileNotFoundError:
            self.reply({"error": "Профиль не найден"}, 404)
        except (ValueError, TypeError, KeyError, RecursionError) as error:
            self.reply({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def start_job(self, data):
        source = data["text"]
        seed = data.get("seed", 0)
        backend = data.get("backend", "vector")
        store = self.collection(backend)
        name = data.get("name", "")
        if not isinstance(source, str) or not source.strip() or len(source) > 30000 or type(seed) is not int:
            raise ValueError("Нужен текст до 30 000 символов и целочисленный seed")
        if name or backend == "vector":
            store.load(name)
        settings = data.get("settings", {})
        Settings(**settings)
        ident = self.server.jobs.start({"text": source, "name": name, "seed": seed,
                                        "backend": backend, "settings": settings,
                                        "home": str(self.server.store.root.parent.resolve())})
        self.reply({"id": ident}, 202)

    def job_response(self, suffix):
        ident, _, file = suffix.partition("/")
        folder, result = self.server.jobs.get(ident)
        if not file:
            self.reply(result)
            return
        if result["status"] != "done" or file not in {"preview.svg", "handwriting.pdf"}:
            raise FileNotFoundError
        with (folder / file).open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf" if file.endswith(".pdf") else "image/svg+xml")
            self.send_header("Content-Length", str((folder / file).stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if file.endswith(".pdf"):
                self.send_header("Content-Disposition", 'attachment; filename="handwriting.pdf"')
            else:
                self.send_header("Content-Security-Policy", "default-src 'none'; img-src data:; sandbox")
            self.end_headers()
            shutil.copyfileobj(stream, self.wfile)

    def preview(self, data):
        source = data["text"]
        seed = data.get("seed", 0)
        if not isinstance(source, str) or len(source) > 30000 or type(seed) is not int:
            raise ValueError("Предпросмотр: до 30 000 символов и целочисленный seed")
        settings = Settings(**data.get("settings", {}))
        report = Report()
        backend = VectorBackend(self.server.store.load(data["name"]), seed, width_variation=settings.width_variation,
                                    height_variation=settings.height_variation,
                                    line_variation=settings.line_variation)
        pages = layout(text_lines(source.split("\n"), markdown=True), backend, settings, report)
        svg = "".join(svg_page(next(pages), settings))
        pages.close()
        self.reply({"svg": svg, "missing": report.as_dict()["missing"]})


def serve(store, host, port):
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        with LocalServer((host, port), store) as server:
            address = host
            if host == "0.0.0.0":
                address = "127.0.0.1"
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                        route.connect(("192.0.2.1", 80))
                        address = route.getsockname()[0]
                except OSError:
                    pass
            print(f"Handwriter · http://{address}:{server.server_port}", flush=True)
            if host == "0.0.0.0":
                print("На планшете откройте IP Mac в той же сети.", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        signal.signal(signal.SIGTERM, previous)
