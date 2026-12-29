"""Package only reviewed Creator sources from a clean checkout, and one original launcher."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "Racing-AI-Creator-Beta-1"
EXE = "Racing AI Creator.exe"
FILES = {
    "LICENSE.txt": "LICENSE",
    "README.txt": "creator/README.txt",
    "Launcher.cs": "creator/Launcher.cs",
    "dependencies.json": "creator/dependencies.json",
    "app/start.py": "creator/start.py",
    "app/profile_run.py": "creator/profile_run.py",
    **{"app/f1_ai/" + path: "src/f1_ai/" + path for path in
       ("__init__.py", "core/__init__.py", "core/contracts.py", "core/reference.py", "core/qss.py")},
}


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args])


def inventory(files):
    return "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in sorted(files.items())).encode()


def review(files):
    allowed = {*FILES, "Example.csv"}
    if files.keys() != allowed:
        raise ValueError("Unexpected Creator inventory")
    for path, data in files.items():
        text = data.decode("utf8")
        if re.search(r"(?i)(?:[a-z]:[\\/](?!/)|f1_25|[.]erp\b|swofty|0x14[0-9a-f]{7}|"
                     r"BEGIN [A-Z ]*PRIVATE KEY|github_pat_|ghp_|ir2formula|steamapps|VitaliyNig)", text):
            raise ValueError(f"Unreviewed reference in {path}")
    if b"MIT License" not in files["LICENSE.txt"]:
        raise ValueError("License missing")
    deps = json.loads(files["dependencies.json"])
    if [p["name"] for p in deps] != ["Python", "NumPy"]:
        raise ValueError("Review runtime changes first")
    for dep, prefix in zip(deps, ("https://www.python.org/ftp/python/", "https://files.pythonhosted.org/packages/")):
        if not dep["url"].startswith(prefix) or not re.fullmatch("[0-9a-f]{64}", dep["sha256"]) or dep["size"] <= 0:
            raise ValueError("Invalid upstream dependency")


def build(work, output):
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit or set aside changes before packaging")
    revision = git("rev-parse", "HEAD").decode().strip()
    files = {path: git("show", revision + ":" + source) for path, source in FILES.items()}
    for path, source in FILES.items():
        if (ROOT / source).read_bytes() != files[path]:
            raise ValueError(f"Source differs from committed bytes: {source}")
    sys.path[:0] = [str(ROOT / "creator"), str(ROOT / "src")]
    from profile_run import example
    files["Example.csv"] = example()
    review(files)
    work.mkdir(parents=True, exist_ok=False)
    (work / "Launcher.cs").write_bytes(files["Launcher.cs"])
    (work / "inventory.txt").write_bytes(inventory(files))
    (work / "dependencies.json").write_bytes(files["dependencies.json"])
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([compiler, "/nologo", "/target:exe", "/platform:x64", "/optimize+", "/debug-",
                    "/warnaserror+", "/codepage:65001", "/out:"+EXE, "/resource:inventory.txt,inventory",
                    "/resource:dependencies.json,dependencies", "/r:System.IO.Compression.FileSystem.dll",
                    "/r:System.Web.Extensions.dll", "/r:System.Windows.Forms.dll", "Launcher.cs"],
                   cwd=work, check=True)
    exe = (work / EXE).read_bytes()
    if not exe.startswith(b"MZ") or any(p in exe for s in (str(ROOT), str(work), os.environ["USERPROFILE"])
                                         for p in (s.encode(), s.encode("utf-16le"))):
        raise ValueError("Check launcher origin or debug configuration")
    files[EXE] = exe
    files["CHECKSUMS.sha256"] = inventory(files)
    output.mkdir(parents=True, exist_ok=False)
    target = output / (NAME + ".zip")
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
        for name, body in sorted(files.items()):
            z.writestr(NAME + "/" + name, body)
    with ZipFile(target) as z:
        if z.testzip() or z.namelist() != [NAME + "/" + k for k in sorted(files)]:
            raise ValueError("Unexpected archive inventory")
        if any(z.read(NAME + "/" + k) != v for k, v in files.items()):
            raise ValueError("Archive content mismatch")
    digest = inventory({target.name: target.read_bytes()})
    (output / "SHA256SUMS.txt").write_bytes(digest)
    print(f"Checked {len(files)} Creator files from {revision}\n{digest.decode().strip()}")


if __name__ == "__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
