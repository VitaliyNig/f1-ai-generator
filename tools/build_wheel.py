"""Build the portable wheel from the same commit, in a disposable build area."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def build(repo, revision, work, output):
    if any(output.glob("*.whl")):
        raise FileExistsError("Use a fresh preview directory")
    revision = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], text=True
    ).strip()
    if len(revision) != 40 or not set(revision) <= set("0123456789abcdef"):
        raise ValueError("Expected a complete source revision")
    timestamp = subprocess.check_output(
        ["git", "-C", repo, "show", "-s", "--format=%ct", revision], text=True
    ).strip()
    if not timestamp.isdigit():
        raise ValueError("Invalid commit timestamp")
    archive = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=zip", revision, "src", "README.md", "LICENSE", "pyproject.toml"]
    )
    with tempfile.TemporaryDirectory(dir=work, prefix="wheel-") as name:
        tree = Path(name)
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            for info in files.infolist():
                if info.is_dir():
                    continue
                path = (tree / info.filename).resolve()
                if not path.is_relative_to(tree) or path.suffix not in {".py", ".md", ".toml", ""}:
                    raise ValueError(f"Unexpected wheel source {info.filename}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(files.read(info))
        # A wheel can be installed far from a Git checkout. Embed provenance
        # without modifying a source file or requiring git at runtime.
        with (tree / "src/f1_ai/_revision.py").open("x", encoding="ascii", newline="\n") as marker:
            marker.write(f'REVISION = "{revision}"\n')
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--no-index",
                "--no-cache-dir",
                "--disable-pip-version-check",
                "--wheel-dir",
                output,
                tree,
            ],
            env=dict(os.environ, SOURCE_DATE_EPOCH=timestamp),
            cwd=tree,
            check=True,
        )
        (wheel,) = output.glob("*.whl")
        with zipfile.ZipFile(wheel) as files:
            names = files.namelist()
            if files.testzip() is not None or len(names) != len(set(names)):
                raise ValueError("Invalid wheel")
            code = {p.relative_to(tree / "src").as_posix(): p for p in (tree / "src/f1_ai").rglob("*.py")}
            if set(code) != {n for n in names if n.startswith("f1_ai/")}:
                raise ValueError("Input and packaged modules differ")
            if any(files.read(n) != p.read_bytes() for n, p in code.items()):
                raise ValueError("Packaged source changed")
            if not any(n.endswith(".dist-info/licenses/LICENSE") for n in names):
                raise ValueError("Missing license")
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        with (output / "WHEEL-SHA256.txt").open("x", encoding="ascii", newline="\n") as checksums:
            checksums.write(f"{digest}  {wheel.name}\n")
        print(f"Verified all {len(code)} modules in {wheel.name}")


if __name__ == "__main__":
    build(
        Path(__file__).resolve().parents[1], sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    )
