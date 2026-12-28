"""Create new result directories, exposing only completed calculations."""
from contextlib import contextmanager
from pathlib import Path
import tempfile


@contextmanager
def output_tree(destination):
    """Report-only calls write nothing. Refuse existing outputs and clean up failed jobs."""
    if destination is None:
        yield None
        return
    path = Path(destination).absolute()
    if not path.name or path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise FileExistsError("Choose a new directory in an existing parent")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".f1-ai-") as staging:
        tree = Path(staging) / "results"
        tree.mkdir()
        yield tree
        if path.exists() or path.is_symlink():
            raise FileExistsError("Output directory appeared during generation")
        tree.rename(path)
