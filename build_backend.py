"""Build the dependency-free wheel without downloading a build backend."""
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


NAME = "handwriter-0.1.0"
INFO = f"{NAME}.dist-info"
META = "Metadata-Version: 2.1\nName: handwriter\nVersion: 0.1.0\nRequires-Python: >=3.9\n"


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return _wheel(wheel_directory, editable=False)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    return _wheel(wheel_directory, editable=True)


def _wheel(wheel_directory, editable):
    filename = f"{NAME}-py3-none-any.whl"
    root = Path(__file__).parent
    with ZipFile(Path(wheel_directory) / filename, "w", ZIP_DEFLATED) as wheel:
        records = []

        def write(name, content):
            data = content.encode() if isinstance(content, str) else content
            wheel.writestr(name, data)
            checksum = urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode("ascii")
            records.append(f"{name},sha256={checksum},{len(data)}\n")

        if editable:
            write("handwriter.pth", str(root.resolve()) + "\n")
        else:
            for path in sorted((root / "handwriter").iterdir()):
                if path.suffix in {".py", ".html", ".js", ".css"}:
                    write(path.relative_to(root).as_posix(), path.read_bytes())
        write(f"{INFO}/METADATA", META)
        write(f"{INFO}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        write(f"{INFO}/entry_points.txt", "[console_scripts]\nhandwriter = handwriter.cli:main\n")
        wheel.writestr(f"{INFO}/RECORD", "".join(records) + f"{INFO}/RECORD,,\n")
    return filename
