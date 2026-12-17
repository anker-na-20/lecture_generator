"""One generation process at a time, with on-disk PDF and preview."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from .profiles import atomic_write


class WebJobs:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory(prefix="handwriter-web-")
        self.job = None

    def start(self, data):
        if self.job is not None and self.job[2].poll() is None:
            raise ValueError("Генерация уже выполняется. Дождитесь результата или отмените её.")
        # Retain only the latest result.
        if self.job is not None:
            self._remove_folder()
        ident = uuid4().hex
        folder = Path(self.temp.name) / ident
        atomic_write(folder / "request.json", json.dumps(data, ensure_ascii=False).encode())
        with (folder / "worker.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-m", "handwriter.web_render", str(folder)],
                                       stdout=log, stderr=log)
        self.job = ident, folder, process
        return ident

    def _remove_folder(self):
        _, folder, _ = self.job
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
        self.job = None

    def get(self, ident):
        if self.job is None or ident != self.job[0]:
            raise FileNotFoundError
        _, folder, process = self.job
        if (folder / "result.json").is_file():
            return folder, json.loads((folder / "result.json").read_text())
        if process.poll() is None:
            return folder, {"status": "running"}
        return folder, {"status": "error", "error": "Генерация остановлена."}

    def cancel(self, ident):
        self.get(ident)
        process = self.job[2]
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self):
        if self.job is not None:
            self.cancel(self.job[0])
        self.temp.cleanup()
