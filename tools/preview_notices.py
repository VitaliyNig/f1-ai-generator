"""Collect notices for a local Windows development build."""
from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys

out = Path(sys.argv[1])/"notices"
out.mkdir()
home = Path(sys.base_prefix)
shutil.copyfile(home/"LICENSE.txt", out/"Python.txt")
for directory in (home/"tcl").glob("*"):
    for file in directory.glob("license*"):
        if file.is_file():
            shutil.copyfile(file, out/(directory.name+"-"+file.name))
for name in ("numpy", "scipy", "pyinstaller"):
    dist = distribution(name)
    for entry in dist.files:
        if ".dist-info" in str(entry) and any(k in entry.name.lower() for k in ("license", "copying", "notice")):
            target = out/name/Path(*entry.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry.locate(), target)
    if not (out/name).is_dir():
        raise ValueError(f"No notice for {name}")
