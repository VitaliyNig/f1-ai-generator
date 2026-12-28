"""Validate local Markdown links and copy the offline guides without repository metadata."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys


BASE = Path(__file__).resolve().parents[1]
GUIDES = ("README", "ARCHITECTURE", "CONTRIBUTING", "GOVERNANCE", "SECURITY", "BENCHMARKS", "ROADMAP", "CHANGELOG")


def guides(base):
    paths = {base / "LICENSE", *(base / (name + ".md") for name in GUIDES)}
    for directory in ("docs", "research"):
        paths.update((base / directory).glob("*.md"))
    result = []
    for path in sorted(paths):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(base):
            raise ValueError(f"Missing or nonlocal guide {path.name}")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.md)?", path.name):
            raise ValueError("Unexpected documentation path")
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if link.startswith(("https://", "#")):
                continue
            target = (path.parent / link.partition("#")[0]).resolve()
            if target not in paths:
                raise ValueError(f"Unbundled reference in {path.name}: {link}")
        result.append(path.relative_to(base))
    return result


def collect(destination):
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=BASE).split(b"\0"))
    for filename in guides(BASE):
        if filename.as_posix().encode("ascii") not in tracked:
            raise ValueError(f"Untracked preview guide {filename}")
        target = destination / filename
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists() or target.is_symlink():
            raise FileExistsError("Use a fresh preview directory")
        shutil.copyfile(BASE / filename, target)
    if guides(BASE) != guides(destination):
        raise ValueError("Incomplete offline documentation")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]).resolve(strict=True))
    else:
        print(f"Checked {len(guides(BASE))} local documents")
