# Architecture and API v1

```text
GUI → CLI → operation registry → F1 25 package and installation handlers
Host application → pinned Python package → F1 25 adapter
                                       ↓
                          normalized grids and vehicle laws
                                       ↓
                   QSS, geometry and periodic optimization
```

The core imports neither a game nor a UI. It uses NumPy and SciPy. Radau optimization lazily imports CasADi. The F1 25 adapter owns native coordinates, spline cubics, effective grip, controller settings, wing maps, VTF, ERS and archive interpretation. The integration currently resolves Swofty schema 1 explicitly. Unknown builds cannot request a vehicle calculation.

## API

```python
from f1_ai.api import adapter
from f1_ai.catalog import operation

game = adapter("f1_25", api=1)
build = game.detect(game_directory)
build.require("profiles")
summary = operation(game.game, "inspect")(track_zip)
report = operation(game.game, "profiles")(
    track_zip, directory=game_directory, classes=["f1_2025"], fuel_kg=5., qualifying=True
)
```

The measured trajectory adapter calls the same mesh and Radau implementation as the embedded worker. It owns native gate bounds, collision queries, branch pins, shift validation and the class ensemble. The standalone front end resolves all local inputs before solving. Diagnostic calculations may return incomplete contact evidence. The measured command requires three real VTF categories and separates a continuous solution from the checked native curve. See [trajectory review](docs/TRAJECTORY.md).

The offline [measurement layer](docs/TELEMETRY.md) aligns SI observations and exposes a training and validation comparison. F1 25 formula mapping, packed packet layout, timing and contact logic stay in the adapter. Recorded evidence cannot enter an export or mutate a solver. A client may supply a trusted resolver for its legacy CSV metadata. The standalone command accepts explicit capture paths only.

Versioned entry points are adapter, GameBuild, Circuit and optimize in f1_ai.api. Package-specific operations above remain experimental. A Circuit has one XYZ position and unit lateral normal per sample, Y up. Supply non-negative widths in metres. Its interval is [-right_m, left_m] in the supplied signed direction. Do not repeat the finish sample. The native adapter orients the two bounds according to the game's signed normals.

The grid kernel expects stations_m starting at zero, length_m including the closing arc, grade_rad, absolute kappa_h and signed kappa_v in inverse metres. Positive vertical curvature adds load. Incoming bank is positive toward the inside. Velocity is in m/s, forces in N, mechanical power in W and energy in J. The public API must preserve native metadata outside the kernel.

Package, API, core, adapter, game version, build SHA, project format, resource family, championship set, calibration and model are separate. A missing telemetry protocol means no native protocol support. GameBuild.cache_key includes these fields, configuration and source hashes. Reports store keys, no cross-run disk cache is enabled here. Host applications must pin reviewed commits, verify content, and invalidate dependent outputs on changes.

## Native output

`games.f1_25.native` prepares one set of measured inputs. `Job.solve` produces brakes, VP and optional strategy fragments. `export_plan` validates per-car ownership and gathers permitted replacements. The Swofty integration controls the ZIP, fuel document merge and publication. See [export and integrity checks](docs/EXPORT.md). The normalized kernel has no knowledge of ERPs or ZIPs.

## Extending the system

See the [developer guide](docs/DEVELOPMENT.md) for runnable examples, adapter operations, unit conventions and an integration checklist.

For a research vehicle, implement the force and power methods shown in benchmarks.ReferenceVehicle and pass it explicitly to simulate. Record its ID, units, inputs, domain, assumptions, validation and compatibility. Use separate configuration for experimental solvers. Stable promotion requires a second review.

For a new game, independently inventory archives and versions, units, coordinates, physical data, controllers, telemetry and championship rules. Implement the Adapter protocol, capability checks, game-local codecs and calibration, then register explicitly. Preserve unknown metadata. Use contract, round-trip and independent benchmark sets keyed to each verified build. Test in game, publish limits, then consider experimental support. Start F1 27 only after evidence exists. No format, grid spacing, model or coefficient is inherited by default.
