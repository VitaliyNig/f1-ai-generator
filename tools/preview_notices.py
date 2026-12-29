"""Check the collected Windows runtime against local Python and wheel records."""

from __future__ import annotations

import argparse
import base64
import hashlib
from importlib import import_module
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import sys

import pefile


def checked_package(name):
    dist = distribution(name)
    if import_module(name).__version__ != dist.version or not dist.files:
        raise ValueError(f"{name} metadata mismatch. Use a clean installation with matching wheel records.")
    entries = {item.as_posix(): item for item in dist.files}
    return dist, entries


def check_record(entry, path):
    if not entry or not entry.hash or entry.hash.mode != "sha256" or path.stat().st_size != entry.size:
        raise ValueError(f"Missing SHA-256 or incorrect size for {path.name}")
    digest = hashlib.sha256(path.read_bytes())
    if base64.urlsafe_b64encode(digest.digest()).decode("ascii").rstrip("=") != entry.hash.value:
        raise ValueError(f"Contents differ from the wheel record for {path.name}")
    return digest.hexdigest()


def shared_runtime(runtime):
    """Match the same Windows C++ runtime in both wheels by path and by RECORD."""
    owners = {key: checked_package(key)[1] for key in ("numpy", "embreex")}
    common = {}
    for key, entry in owners["embreex"].items():
        if not key.startswith("embreex.libs/msvcp140-") or not key.endswith(".dll"):
            continue
        provider = "numpy.libs/" + entry.name
        if provider not in owners["numpy"]:
            continue
        path = runtime / provider
        first = check_record(owners["numpy"][provider], path)
        second = check_record(entry, path)
        if first != second:
            raise ValueError(f"Different shared runtime {entry.name}")
        common[key] = dict(provider=provider, sha256=first)
    return common


def stage(source, bundle):
    # Installer logs and entry point tables describe the build environment.
    # Preserve the packaged metadata and all license files byte for byte.
    runtime = source / "_internal"
    duplicates = set()
    shared = shared_runtime(runtime)
    for relative, link in shared.items():
        copy = runtime / relative
        if not copy.is_file() or copy.read_bytes() != (runtime / link["provider"]).read_bytes():
            raise ValueError(f"Conflicting shared runtime {relative}")
    # With wheels on a supplementary import path PyInstaller may also put
    # copies at the root. Keep the verified version in its wheel location.
    for package in ("numpy", "scipy", "embreex"):
        for library in (runtime / (package + ".libs")).glob("*.dll"):
            other = runtime / library.name
            if other.exists():
                if other.read_bytes() != library.read_bytes():
                    raise ValueError(f"Conflicting native modules {library.name}")
                duplicates.add(library.name)

    def omit(directory, names):
        if Path(directory) == runtime:
            return duplicates
        if Path(directory) == runtime / "embreex.libs":
            return {Path(key).name for key in shared}
        if Path(directory).name.endswith(".dist-info"):
            return set(names) - {"METADATA", "WHEEL", "licenses", "LICENSE.txt"}
        return set()

    shutil.copytree(source, bundle, ignore=omit)
    (bundle / "notices").mkdir()


def collect_notices(home, packages, out):
    shutil.copyfile(home / "LICENSE.txt", out / "Python.txt")
    for directory in (home / "tcl").glob("*"):
        for file in directory.glob("license*"):
            if file.is_file():
                shutil.copyfile(file, out / (directory.name + "-" + file.name))
    for name in ("numpy", "scipy", "embreex", "PyInstaller"):
        dist, entries = packages[name]
        for entry in entries.values():
            if not entry.parts[0].endswith(".dist-info") or ".." in entry.parts:
                continue
            if not any(k in entry.name.lower() for k in ("license", "copying", "notice")):
                continue
            file = Path(entry.locate()).resolve()
            if not file.is_relative_to(Path(dist.locate_file("")).resolve()):
                raise ValueError(f"Unexpected notice path for {name}")
            check_record(entry, file)
            target = out / name.lower() / Path(*entry.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        if not (out / name.lower()).is_dir():
            raise ValueError(f"No notice for {name}")


def imports(path):
    keys = ("IMPORT", "DELAY_IMPORT")
    with pefile.PE(str(path), fast_load=True) as image:
        if image.FILE_HEADER.Machine != pefile.MACHINE_TYPE["IMAGE_FILE_MACHINE_AMD64"]:
            raise ValueError(f"Expected Windows x64 module {path.name}")
        image.parse_data_directories(
            directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_" + k] for k in keys]
        )
        return sorted(
            {item.dll.decode("ascii").lower() for k in keys for item in getattr(image, "DIRECTORY_ENTRY_" + k, ())}
        )


def audit(bundle):
    runtime = bundle / "_internal"
    home = Path(sys.base_prefix)
    packages = {name: checked_package(name) for name in ("numpy", "scipy", "embreex", "PyInstaller")}
    if (runtime / "casadi").exists():
        dist = distribution("casadi")
        packages["casadi"] = dist, {entry.as_posix(): entry for entry in dist.files}

    boot = packages["PyInstaller"][1]["PyInstaller/bootloader/Windows-64bit-intel/run.exe"]
    inventory = dict(
        schema="windows-runtime/1",
        python=sys.version.split()[0],
        versions={name: dist.version for name, (dist, _) in packages.items()},
        bootloader_sha256=check_record(boot, Path(boot.locate())),
        metadata={},
        files={},
    )
    if not (bundle / "f1-ai.exe").is_file() or not (runtime / "python314.dll").is_file():
        raise ValueError("Missing executable or Python runtime")
    metadata = {name + "-" + packages[name][0].version + ".dist-info": name for name in ("numpy", "embreex")}
    if {folder.name for folder in runtime.glob("*.dist-info")} != set(metadata):
        raise ValueError("Expected the matching NumPy and embreex metadata only")
    for name, owner in metadata.items():
        folder = runtime / name
        if not (folder / "METADATA").is_file():
            raise ValueError(f"Missing matching {owner} metadata")
        for file in folder.rglob("*"):
            if file.is_file():
                key = file.relative_to(runtime).as_posix()
                inventory["metadata"][key] = check_record(packages[owner][1].get(key), file)
    native = packages["embreex"][1]
    expected = {key for key in native if key.lower().endswith((".dll", ".pyd"))}
    inventory["shared_runtime"] = shared_runtime(runtime)
    if not expected or any(not (runtime / key).is_file() for key in expected - inventory["shared_runtime"].keys()):
        raise ValueError("Missing a native embreex component")

    names = set()
    for path in sorted(bundle.rglob("*")):
        if path.suffix.lower() not in {".dll", ".pyd", ".exe"}:
            continue
        key = path.relative_to(bundle).as_posix()
        if path.name.lower() in names:
            raise ValueError(f"Duplicate native module {path.name}")
        names.add(path.name.lower())
        if key == "f1-ai.exe":
            source = "PyInstaller output"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        elif path.parent == runtime:
            for candidate in (home / path.name, home / "DLLs" / path.name):
                if candidate.is_file() and candidate.read_bytes() == path.read_bytes():
                    source = "CPython/" + candidate.relative_to(home).as_posix()
                    break
            else:
                raise ValueError(f"Unverified runtime library {key}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            rel = path.relative_to(runtime)
            source = rel.parts[0].removesuffix(".libs")
            if source not in ("numpy", "scipy", "casadi", "embreex"):
                raise ValueError(f"Unexpected runtime library {key}")
            digest = check_record(packages[source][1].get(rel.as_posix()), path)
        inventory["files"][key] = dict(
            source=source, sha256=digest, bytes=path.stat().st_size, imports=imports(path)
        )
    external = {dll for row in inventory["files"].values() for dll in row["imports"]} - names
    # Explicitly review new OS imports. The build host may have extra libraries installed.
    system = {
        "advapi32",
        "bcrypt",
        "comctl32",
        "comdlg32",
        "crypt32",
        "gdi32",
        "imm32",
        "iphlpapi",
        "kernel32",
        "msvcrt",
        "netapi32",
        "ole32",
        "oleaut32",
        "propsys",
        "rpcrt4",
        "shell32",
        "user32",
        "userenv",
        "version",
        "ws2_32",
    }
    system_dlls = {item + ".dll" for item in system}
    for dll in external:
        if not dll.startswith("api-ms-win-") and dll not in system_dlls:
            raise ValueError(f"Review unresolved dependency {dll}")
    inventory["system_imports"] = sorted(external)
    return packages, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--stage", type=Path, help="copy from this fresh PyInstaller output before adding extras")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.stage:
        stage(args.stage.resolve(), bundle)
        return
    packages, inventory = audit(bundle)
    out = bundle / "notices"
    collect_notices(Path(sys.base_prefix), packages, out)
    with (out / "runtime.json").open("x", encoding="utf-8") as file:
        json.dump(inventory, file, indent=2, sort_keys=True)
    print(f"Checked {len(inventory['files'])} Windows binaries and {len(inventory['metadata'])} metadata files")


if __name__ == "__main__":
    main()
