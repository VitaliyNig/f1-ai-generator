"""Display metadata shared by the standalone CLI and desktop."""

from .games.f1_25 import CLASSES, F125

GAMES = {
    F125.game: dict(
        game=F125.game,
        adapter=F125.version,
        title="F1 25",
        status="experimental",
        classes=CLASSES,
        wing_options=("very_low", "low", "medium", "high", "very_high"),
    ),
}
