"""Copy a reviewed, replaceable subset of the installed Windows CasADi wheel.

This is for a local preview. The installed notices are evidence for review.
Do not publish this directory on the strength of the local checks alone.
"""

from __future__ import annotations

import base64
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import sys


MODULES = ("__init__.py", "casadi.py")
EXTENSION = "_casadi.pyd"
PLUGIN = "libcasadi_nlpsol_ipopt.dll"
LIBRARIES = (
    "libcasadi.dll",
    "libcasadi-tp-openblas.dll",
    "libipopt-3.dll",
    "libcoinmumps-3.dll",
    "libcoinmetis-2.dll",
    "libgcc_s_seh-1.dll",
    "libgfortran-5.dll",
    "libquadmath-0.dll",
    "libstdc++-6.dll",
    "libwinpthread-1.dll",
)
NOTICES = (
    "casadi/LICENSE/LICENSE.txt",
    "ipopt-external/LICENSE",
    "metis-external/LICENSE",
    "mumps-external/LICENSE",
    "openblas-external/LICENSE",
)


def verify_libraries(directory):
    """Refuse an unexpected local DLL or a missing declared dependency."""
    import pefile

    candidates = {p.name.lower(): p for p in directory.iterdir() if p.suffix.lower() in (".dll", ".pyd")}
    todo = [EXTENSION, PLUGIN]
    graph = {}
    while todo:
        item = todo.pop().lower()
        if item in graph:
            continue
        path = candidates[item]
        with pefile.PE(str(path), fast_load=True) as image:
            image.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
            deps = {entry.dll.decode("ascii").lower() for entry in image.DIRECTORY_ENTRY_IMPORT}
        graph[item] = sorted(d for d in deps if d in candidates)
        todo.extend(graph[item])
    expected = {name.lower() for name in (EXTENSION, PLUGIN, *LIBRARIES)}
    if set(graph) != expected:
        raise ValueError(f"Review the changed CasADi runtime dependency set: {sorted(set(graph) ^ expected)}")
    return graph


def collect(bundle):
    dist = distribution("casadi")
    if dist.version != "3.8.2" or sys.platform != "win32" or sys.version_info[:2] != (3, 14):
        raise ValueError("Review the installed CasADi wheel and Python ABI before packaging")
    directory = Path(dist.locate_file("casadi")).resolve()
    entries = {str(f).replace("\\", "/"): f for f in dist.files}
    manifest = dict(version=dist.version, imports=verify_libraries(directory), files={})
    runtime = bundle / "_internal"
    home = Path(sys.base_prefix)
    # The wheel uses the CPython stable ABI. PyInstaller only sees python314.dll
    # because the replaceable extension is deliberately outside its graph.
    if (home / "python314.dll").read_bytes() != (runtime / "python314.dll").read_bytes():
        raise ValueError("Python runtime mismatch")
    bridge = (home / "python3.dll").read_bytes()
    target_bridge = runtime / "python3.dll"
    if target_bridge.exists():
        if target_bridge.read_bytes() != bridge:
            raise ValueError("Unexpected stable ABI binary")
    else:
        with target_bridge.open("xb") as stream:
            stream.write(bridge)
    manifest["python3_abi_sha256"] = hashlib.sha256(bridge).hexdigest()
    target = runtime / "casadi"
    notices = bundle / "notices" / "casadi"
    target.mkdir()
    notices.mkdir()

    def copy_checked(relative, output):
        item = entries["casadi/" + relative]
        path = Path(item.locate()).resolve()
        if not path.is_relative_to(directory) or item.hash is None or item.hash.mode != "sha256":
            raise ValueError(f"Missing wheel entry hash for {relative}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw)
        if base64.urlsafe_b64encode(digest.digest()).decode("ascii").rstrip("=") != item.hash.value:
            raise ValueError(f"Modified wheel entry {relative}")
        output.parent.mkdir(exist_ok=True, parents=True)
        with output.open("xb") as stream:
            stream.write(raw)
        manifest["files"][relative] = digest.hexdigest()

    for name in (*MODULES, EXTENSION, PLUGIN, *LIBRARIES):
        copy_checked(name, target / name)
    for name in NOTICES:
        copy_checked("include/licenses/" + name, notices / name)
    with (notices / "inventory.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    (bundle / "LOCAL-PREVIEW.txt").write_text(
        "Local unsigned preview. Do not redistribute.\n"
        "The optional, replaceable CasADi runtime is in _internal/casadi.\n"
        "The solver notices and file inventory are under notices/casadi.\n"
        "See docs/DISTRIBUTION.md for outstanding redistribution checks.\n",
        encoding="utf-8",
    )
    print(f"Checked {len(manifest['imports'])} native solver files")


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve())
