"""Version 1 independent boundary for numerical and game-specific callers."""
from dataclasses import dataclass
from typing import Protocol

from . import API_VERSION, CORE_VERSION, __version__

DEFAULT_GAME = "f1_25"


@dataclass(frozen=True)
class GameBuild:
    game: str
    version: str
    build: str
    adapter: str
    capabilities: tuple[str, ...]
    classes: tuple[str, ...]
    resource_format: str
    calibration: str
    model: str
    championship: str
    telemetry: str | None = None
    project_format: str | None = None

    def require(self, feature):
        if feature not in self.capabilities:
            raise ValueError(f"{self.game} build {self.build[:12]} does not support {feature}")

    def cache_key(self, inputs: dict[str, str], config: dict) -> str:
        import hashlib
        import json
        record = [__version__, CORE_VERSION, API_VERSION, vars(self), inputs, config]
        encoded = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()


class Adapter(Protocol):
    game: str
    version: str

    def detect(self, directory) -> GameBuild: ...
    def fleet(self, directory, classes) -> dict: ...


def adapter(game: str, *, api=API_VERSION) -> Adapter:
    if api != API_VERSION:
        raise ValueError(f"Unsupported API version {api}")
    if game == "f1_25":
        from .games.f1_25 import F125
        return F125()
    raise ValueError(f"Unsupported game {game}")


@dataclass(frozen=True)
class Circuit:
    """Closed 3D line in metres, Y up. Normals point toward positive offsets."""
    points_m: object
    normals: object
    left_m: object
    right_m: object

    def arrays(self):
        import numpy as np
        p, n, a, b = [np.asarray(v, float) for v in vars(self).values()]
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 4 or p.shape != n.shape:
            raise ValueError("Expected at least four XYZ samples and unit normals")
        if a.shape != (len(p),) or b.shape != a.shape or (a < 0).any() or (b < 0).any():
            raise ValueError("Invalid left/right widths")
        if not all(np.isfinite(v).all() for v in (p, n, a, b)):
            raise ValueError("Non-finite circuit")
        if not np.allclose(np.linalg.norm(n, axis=1), 1.0):
            raise ValueError("Expected unit normals")
        lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        if (lengths < 0.25).any():
            raise ValueError("Mesh spacing must be at least 0.25 m, omit duplicate finish")
        return p, n, a, b, np.r_[0., np.cumsum(lengths)]


def optimize(circuit: Circuit):
    """Minimum-curvature candidate. Independent of native gate and collision checks."""
    from .core.optimization import _solve_convex_path_qp
    p, n, a, b, s = circuit.arrays()
    offsets = _solve_convex_path_qp(s[:-1], s[-1], p, n, -b, a)
    return p + n * offsets[:, None]
