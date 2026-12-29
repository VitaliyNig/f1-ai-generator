# F1 AI Generator

Optimize a racing line, calculate three-dimensional speed profiles and rebuild the AI for a compatible Swofty track. The offline preview writes per-team brake settings, VP clocks and strategy tables to a new folder or a separate verified track ZIP. It leaves the source package and game installation untouched.

**Beta 1** · Keep the full application private. The [Creator package](docs/DISTRIBUTION.md) covers independent CSV analysis only.

## Quick start on Windows

For an existing local Windows preview, verify the checksums in [Distribution](docs/DISTRIBUTION.md) and open `f1-ai.exe`. The [desktop guide](docs/DESKTOP.md) covers the offline workflow, plot controls and safe export. No Python installation is needed for this folder.

The app opens in English on first use. Select **RU** for Russian or **EN** to return to English. The app remembers your choice. [Инструкция на русском](docs/START_RU.md).

Drop a track ZIP into the window. Check the detected game and output location, then press **Calculate and apply all**. The [guided workflow](docs/APPLY.md) requires the full local solver and verifies a new ZIP. The same action is available as `f1-ai.exe apply track.zip`.

Open **Run log** (Ctrl+L) to see where a calculation stopped and what to check next. A warning can accompany a verified ZIP. Check the output status at the top of the [run log](docs/DESKTOP.md#run-log) before retrying.

To run from source, use 64-bit Python 3.14 with Tk and a local checkout. In PowerShell, from the repository root, run

```powershell
py -3.14 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install ".[ocp,pit]"
& $python -m f1_ai benchmark --human
& $python -m f1_ai.gui
```

The guided run tries [bounded pit corrections](docs/PIT_CLEARANCE.md) and updates [driver aids](docs/DRIVER_AIDS.md). Choose **Settings** to retain authored controls or hints, or require the full pit check before saving. Use **Pit clearance** to inspect the route without writing a ZIP. On the Windows preview, `f1-ai.exe --check-pit` verifies the bundled ray tracer.

The [measured trajectory review](docs/TRAJECTORY.md) runs the full 3D solver and can check proposed gate changes in memory. An unsafe or unverified candidate never changes a track package.

The Python package installs the `f1-ai` and `f1-ai-gui` commands. Offline use works after installing dependencies. For development, install with `pip install -e ".[ocp,pit]"` to include CasADi and the pit ray tracer. The synthetic benchmark needs neither Blender nor game assets.

## Local track analysis

```powershell
$game = "C:\Games\F1 25"
$track = ".\track.zip"
& $python -m f1_ai games
& $python -m f1_ai detect $game
& $python -m f1_ai native-reference --game $game --track monza --out monza.json --human
& $python -m f1_ai inspect $track --human
& $python -m f1_ai validate $track --human
& $python -m f1_ai profiles $track --game $game --class f1_2026 --qualifying --fuel 5 --human --out lap.json
& $python -m f1_ai optimize $track --out candidate.json --human
& $python -m f1_ai trajectory $track --game $game --transfer --out gates.json --human
& $python -m f1_ai generate $track --game $game --mode measured --directory .\results --human
& $python -m f1_ai strategy $track --game $game --complete-roster --directory .\fleet --human
& $python -m f1_ai export $track --game $game --verify-only --human
```

Use new output filenames. Keep full reports local. For a support request use `--diagnostics check.zip` and inspect the contents before sharing. Nothing is sent automatically.

| Target | Status |
| --- | --- |
| F1 25 Steam 1.27, executable SHA-256 `46009bd31f49d93a92d73cbd0b66131d2b37964a92da7293168d3c3a872d9389` | ERP v3, BXML and VP input, F1 2025, F1 2026 and F2 2025 handling, QSS, pit and qualifying ERS analysis, native fragment generation, measured TRN, granular fuel, tyres and ERS |
| Other executable or missing handling assets | Package inspection only. Vehicle analysis fails closed |
| [Apply racing line and AI](docs/APPLY.md) | Experimental for complete single-layout packages with verified game assets and CasADi/IPOPT |
| [Offline export](docs/EXPORT.md) | Experimental for supported full-roster packages with an existing line and measured surface |
| [Physics lab](docs/PHYSICS_LAB.md) | 21 synthetic controls with separate numerical and physical evidence, model selection and comparison |
| [Installed references](docs/INSTALLED_REFERENCES.md) | Compare native and generated clocks, brakes and strategy for up to 28 local layouts. No game launch or output package |
| [Recorded telemetry](docs/TELEMETRY.md) | Aligned lap, recorded AI cohort, held-out error and offline paired qualifying observations |
| Full TRN certification, in-game validation, future games | Unavailable |

[User guide](docs/USAGE.md) · [Desktop](docs/DESKTOP.md) · [Measurement rules](docs/METRICS.md) · [Developer guide](docs/DEVELOPMENT.md) · [API and architecture](ARCHITECTURE.md) · [Models](docs/MODELS.md) · [Benchmarks](BENCHMARKS.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md)

Original code is distributed under [MIT](LICENSE). Game data and third-party components retain their own terms. See [distribution review](docs/DISTRIBUTION.md).
