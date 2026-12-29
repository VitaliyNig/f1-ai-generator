# Developer guide

## An independent calculation

Install the Python package following the [quick start](../README.md). Run this example with Python 3.14 and the numerical dependencies. It constructs a circular corridor with one locked point and a separate point-mass speed control. Neither calculation requires a local installation of a game.

```python
import sys
import math
import numpy as np
from f1_ai.api import Circuit, optimize
from f1_ai.benchmarks import ReferenceVehicle, simulate

angle = np.arange(60) * math.tau / 60
normals = np.column_stack((np.cos(angle), np.zeros_like(angle), np.sin(angle)))
width = np.full(len(angle), 1.5)
width[0] = 0.0
points = 100.0 * normals
line = optimize(Circuit(points, normals, width, width))
assert np.array_equal(line[0], points[0])
assert np.max(np.linalg.norm(line - points, axis=1) - width) < 1e-8

solution = simulate(100.0, vehicle=ReferenceVehicle())
assert abs(solution.vmax_mps - math.sqrt(100.0 * 9.80665)) < 1e-8
assert not any(k.startswith(("f1_ai.games", "bpy")) for k in sys.modules)
print(solution.lap_time_s, solution.cycle_residual_mps)
```

The example keeps the analytical radius constant. Converting a candidate into a new speed profile requires resampling the actual three-dimensional curve, grade, curvature, surface and banking. An optimized corridor alone cannot validate a track or guarantee a faster car.

## Calling an adapter

`f1_ai.api` exposes the versioned contracts. `catalog.operation` provides experimental standalone handlers. Run the following in a directory with a local package called `track.zip`, adjusting the installation path as needed. The example creates no files.

```python
from pathlib import Path
from f1_ai.api import adapter
from f1_ai.catalog import GAMES, operation

game_id = "f1_25"
root = Path(r"C:\Games\F1 25")
path = Path("track.zip")
game = adapter(game_id, api=1)
build = game.detect(root)
print(GAMES[game_id]["project_format"], build.version, build.capabilities)
build.require("profiles")
summary = operation(game_id, "inspect")(path)
profiles = operation(game_id, "profiles")(
    path, directory=root, classes=["f1_2026"], fuel_kg=5.0, qualifying=True
)
print(summary["track"], profiles["settings"], profiles["cache_key"])
```

Choose the target explicitly. A static allowlist maps operation names to Python functions. No module, class name or script is loaded from a package. The desktop checks known capabilities before spawning a job. CLI handlers check the actual build again on the selected installation. A validated executable cannot vouch for a modified resource. Decoders and the requested operation verify the remaining inputs. Inspecting a package does not authorize an export.

## Data boundary

| Domain | Input and output contract | Adapter responsibility |
| --- | --- | --- |
| Route and bounds | `Circuit` contains XYZ in metres with Y up, unit positive lateral normals and nonnegative widths. Positive offsets extend to left, negative to minus right. | Orient normals, lock junctions, preserve native branch IDs, tangent and height rules. Omit a repeated endpoint on a closed loop. |
| Surface and kerbs | The numerical grid carries sampled elevation, grade, bank, curvature and optional local grip per station. Grip multipliers lie in (0, 1]. | Resolve contact on collision triangles, classify measured support and retain missing station masks. Unverified contact cannot certify a route. |
| Vehicle and aero | Supply mass in kg, friction parameters, brake force in N, mechanical drive power in W, dimensionless coefficients and separate front and rear activation arrays. | Preserve source identity, compression, tyre and suspension metadata and all powertrain maps. Convert before calculation. Keep controller and championship policies explicit. |
| Energy and strategy | Power in W, time in s, integrated work and storage in J, fuel in kg. Report wear differences in percentage points. | Identify the physical basis and efficiency, restore native units and check every allowance. Rebuild only supported tables. |
| Speed and evidence | `SpeedSolution3D` carries m/s, elapsed seconds, m/s², loads in N, aerodynamic coefficients and seam residual. | Control native step, interpolation, clocks, row identity, rounding and pit limits. Keep signed [residual conventions](METRICS.md) explicit. |
| Telemetry | Supply independent observations, distance in m and speed in m/s on the aligned path. | Resolve packet layouts, session identity, clock and conversion from recorded units. Preserve dropped samples and exclusions in the comparison. |

The low-level `core.qss.solve_grid` takes stations in metres, total length, absolute horizontal curvature and signed vertical curvature in 1/m, grade in radians and inward-positive bank as `phi_in`. Positive vertical curvature adds normal load. You can pass `core.contracts.SpeedGrid` directly with bank in its `bank_in_rad` field and omit `phi_in`. It permits zero-length duplicate intervals already present in native calculations. New distances must never decrease. Angles must be strictly inside ±π/2. Supply `core.contracts.VehicleLaw`, explicitly evaluated aero and power policies and a drive lookup function. `EnergyPolicy()` represents a vehicle without a timed deployment limit. The point-mass example in `benchmarks.simulate` supplies these arguments. Its drive grid spans 0 to 140 m/s at 0.1 m/s. Vehicles may retain additional cut-off samples with matching widths across power modes. Keep surface sampling, tyre force models and measurement conventions separate. [Physical limitations](MODELS.md) apply even to a numerically converged solve.

## Adding another game

1. Record rights to the test inputs, game and distribution channel. Capture executable and resource identities separately. Start with a read-only inventory for each supported build.
2. Study archive structure, resource signatures, byte order, coordinates, units, sampling, row identities, unknown fields and controller behavior. Add small synthetic decoders and round-trip tests before introducing writes. Never commit a game archive.
3. Build independent evidence for handling, power, tyres, suspension, aero, energy, grid and pit limits. Register explicit championship, calibration, physical law, telemetry protocol and project versions. Preserve provenance and native metadata alongside normalized values.
4. Implement `api.Adapter` in a new game module. Return a `GameBuild` with capabilities derived from the verified local resources. Missing prerequisites and unfamiliar signatures must block unsafe work. Key caches and baselines by input digests, configuration and the full version tuple.
5. Register the reviewed implementation in `api.adapter`. Add a separate application descriptor and resolver in `catalog` for operations the game actually implements. Bind format-specific import, export, diagnostic measurements and constraints inside that adapter. Keep synthetic commands free of game imports. Test unsupported IDs and missing capabilities in both CLI and GUI.
6. Compare normalized output with independent analytical controls and local measurements. Start an [experiment](EXPERIMENTS.md) for any model change. Freeze tolerances, circuit families, contact bounds and rejection criteria in advance. Include reverse directions in the same validation fold. Report failures and unmeasured conditions.
7. Verify exports in isolation. Read them back with an independent decoder and compare untouched resources. Require applicable gameplay, pit, traffic, weather, completion and incident evidence from repeated authorized tests before recommending production use. Document limitations of the experimental adapter and seek review before promotion.

For F1 27 every step remains open. Do not copy the existing calibration, grid spacing, header identities or telemetry layout into a new target. Format, vehicle, strategy, telemetry and benchmarking contributors can work independently against these units and synthetic fixtures.

## Reproducing changes

Run `python -B tools/check_suite.py tests` from an installed source checkout and `python -B tools/gui_smoke.py` on a desktop. The runner rejects missing, duplicate and skipped tests. Check the [benchmark protocol](../BENCHMARKS.md) before comparing output. A [Windows preview](DISTRIBUTION.md) needs its own isolated verification. Test checkout changes separately from installed binaries, record the exact revision and preserve the original evidence for rollback.
