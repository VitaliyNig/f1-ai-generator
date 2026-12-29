"""Protect the inputs. Publish completed calculation results under fresh names."""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


class ChangedSource(ValueError):
    """The preview and the requested calculation no longer refer to the same input."""


def installation(game):
    """Treat the asset directory and its containing installation as one input."""
    root = Path(game).absolute()
    if root.name.casefold() == "2025_asset_groups":
        root = root.parent
    return root.resolve()


def fresh_path(destination, *, game=None):
    """Perform the same inexpensive output checks for CLI and library callers."""
    name = Path(destination)
    if not name.name or name.name in {".", ".."} or getattr(os.path, "isreserved", lambda _: False)(name.name):
        raise ValueError("Choose a valid output name")
    if name.is_symlink() or name.exists() or not name.parent.is_dir():
        raise FileExistsError("Choose a new output in an existing directory")
    # Keep the canonical parent for the whole transaction even if a link changes.
    path = name.parent.resolve(strict=True) / name.name
    if game is not None and path.is_relative_to(installation(game)):
        raise ValueError("Write results outside the game installation")
    return path


def suggested_zip(package, game=None):
    """Offer the first unused sibling, falling back to a user folder for protected inputs."""
    source = Path(package).expanduser().resolve()
    parent = source.parent
    if (game and parent.is_relative_to(installation(game))) or not os.access(parent, os.W_OK):
        home = Path.home()
        parent = next(
            (
                p
                for p in (home / "Documents", home / "Downloads", home)
                if p.is_dir()
                and os.access(p, os.W_OK)
                and not (game and p.resolve().is_relative_to(installation(game)))
            ),
            None,
        )
        if parent is None:
            raise ValueError("Choose a writable output directory outside the game")
    for number in range(1, 10001):
        tail = "" if number == 1 else f"_{number}"
        candidate = parent / (source.stem[:160] + "_AI" + tail + ".zip")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise FileExistsError("Choose a new ZIP output filename")


def preflight(args):
    """Check all targets before solving or writing any of them."""
    targets = set()
    for field in ("package", "before", "after", "csv", "report", "cancel_file", "segments", "finish_plane"):
        value = getattr(args, field, None)
        if value is not None:
            targets.add(value.resolve())
    for field in ("additional", "validation", "baseline_run", "candidate_run"):
        for item in getattr(args, field, ()):
            for path in item if isinstance(item, list) else (item,):
                targets.add(path.resolve())
    for field in ("out", "diagnostics", "destination", "directory", "log"):
        value = getattr(args, field, None)
        if value is None:
            continue
        path = fresh_path(value, game=getattr(args, "game", None))
        if path in targets:
            raise ValueError("Use distinct names for inputs, outputs and the cancellation signal")
        targets.add(path)
        setattr(args, field, path)


@contextmanager
def new_file(destination):
    """A competing writer wins. An interrupted write never exposes a partial file."""
    path = fresh_path(destination)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".f1-ai-") as working:
        pending = Path(working) / "candidate.tmp"
        yield pending
        if not pending.is_file() or pending.is_symlink():
            raise ValueError("Expected a complete temporary file")
        if os.name == "nt":
            pending.rename(path)
        else:
            os.link(pending, path)


@contextmanager
def output_tree(destination):
    """Report-only calls write nothing. Clean up after failed and cancelled jobs."""
    if destination is None:
        yield None
        return
    path = fresh_path(destination)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".f1-ai-") as staging:
        tree = Path(staging) / "results"
        tree.mkdir()
        yield tree
        if path.exists() or path.is_symlink():
            raise FileExistsError("Output directory appeared during generation")
        tree.rename(path)
