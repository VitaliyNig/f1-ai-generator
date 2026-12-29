# User guide

A ZIP must contain root-level metadata files named swofty.json and manifest.json. The preview accepts schema 1 track packages declaring f1_25, a track code and a single unambiguous layout in the named ERP. Multi-layout bindings, ZIP comments, encrypted files and unsupported codecs are rejected. Work on a copy from a trusted source.

- [`apply track.zip`](APPLY.md) optimizes and applies a checked OCP line, rebuilds the complete AI and saves a verified copy under a fresh name. The desktop uses this operation. Add `--verify-only` for an in-memory check.
- `discover` lists local Steam installations and compatible builds. It reads known registration paths, Steam library lists and the F1 25 manifest, then checks the executable SHA-256 and required game data. Local paths are included in this report. Use `detect DIR` to check a specific folder. Neither command starts the game.
- `inspect` counts resource types and reports missing geometry. It checks hashes for the selected BXML resources. It does not certify every fragment.
- `validate` checks the main link cycle, gate references, lane geometry and presence of required resource families. This limited check cannot authorize export.
- `profiles` uses installed VTFs in common-first order. Repeat `--class` for f1_2025, f1_2026 and f2_2025. Omit it for all available classes. Select `--team ferrari` or leave the filter unset. The installed roster can include entries without matching packaged controllers.
- Fuel is fixed mass in kg. Grip is a positive multiplier. Pressure is relative to reference atmosphere. Missing manifest values fall back to medium wing and pressure ratio 1 with a warning. Supply `--pressure` and `--wing` to override. The calculation uses measured gate positions, racing offsets and unverified crossfall estimates without native TRN certification. Active aerodynamic zones are disabled in this workflow.
- `--qualifying` finds a common feasible power fraction and records deploy, recovery, store and convergence evidence. F2 reports no hybrid allocation. Check the feasibility flag.
- `--pit 20 60 65` supplies cap, fork and join speeds in m/s for a what-if case. Use the actual appropriate values. The pit solver samples pit_1 on the 5 m grid and maps the limiter from knot fraction to arc distance. Its cap check is discrete. This experiment cannot replace per-class database and 910-row verification.
- [`trajectory`](TRAJECTORY.md) evaluates a measured three-dimensional OCP using the installed fleet. Add `--transfer` for the native gate and BXML review. The JSON separates solver convergence, the selected gate edits and whole-lap quality.
- `optimize` returns the imported and minimum-curvature candidate lines in metres. It does not apply offsets to a track. The candidate still needs TRN, tyre, white-line, opponent and connector checks.
- `telemetry lap.csv lap.json --car f1_2026_vehicle_package/ferrari` expects distance_m,speed_mps, strictly increasing distances, one lap, SI and matching origin. MAE and RMSE are sample weighted. Align conditions separately. No live capture is started.
- `telemetry training.csv lap.json --car f1_2026_vehicle_package/ferrari --format ai --validation other.csv --calibrate` reports five-metre bin residuals and checks a training offset on a distinct session. This comparison uses the opposite sign, observed minus model. See [recorded telemetry](TELEMETRY.md) for recording columns, caveats and `qualifying` packet replay.
- `benchmark --out baseline.json` and `compare baseline.json candidate.json` operate on synthetic reports. Use identical machines and versions.

### Comparing installed references

Run `f1-ai native-reference --game $game --track monza --out monza.json --human` before selecting a larger panel. A failed comparison still produces a report. See the [selection and interpretation guide](INSTALLED_REFERENCES.md) and [measurement rules](METRICS.md). No track ZIP is required.

### Native brake settings and VP clocks

`generate track.zip --game DIR --class f1_2026 --team ferrari --pit-limit-mps 20 --directory NEW` uses the existing lane and marker IDs. Omit the team and class filters for all three racing classes. The example uses a 20 m/s test limit. Supply the actual limit for the intended run. The geometry calculation defaults to medium wing and a pressure ratio of 1.0. No automatic track-specific tuning takes place. TRN, active aero and controller data are outside this calculation.

Provide a native brake schema and both VP blocks per selected team. The generator preserves brake categories, wet and dry rows, the VP state roster and sample counts. The pit axis follows the open pit_1 polyline in 5 m steps. After serialization every interval touching the speed limiter is tested against its cap with a half-ULP allowance for each timestamp. Inspect `report.json`, the XML companion, binary brake settings, TSMD and binary VP files. Omitting `--directory` gives a report only. The command refuses existing output directories and creates no playable track.

### Measured surface mode

Use `generate track.zip --game DIR --mode measured --directory NEW`. This calculation reads the package's TRN collision, TrackSpace knots, active zones, vehicle tables, local database, applicable activation rules and scoped operations. It needs one supported terrain archive with a classified surface at every main and pit station. An unsupported or unmeasured input fails the request. Use geometry mode as a separate limited experiment.

The two 910 rows and the post-serialization VP check use the same per-category speed. A disagreement between applicable race and sprint settings aborts the calculation. Matching controller tables come from the package or a local same-team ERP for the configured wing. `conditions` records terrain coverage, settings provenance and the input database digest. Each vehicle has separate VTF and controller fingerprints. No native program or package operation is launched.

Use `--complete-roster` to include additional F2 seasons, World and both brake-only safety cars when present. World retains the incoming 910 speed because the database mapping is unresolved. The safety cars use an explicitly approximate profile and the F1 2025 speed. Their runtime behavior remains unverified.

`--wing auto` compares the five wing levels by predicted fleet race time. Manual `--pressure` and `--wing` are experimental overrides. A change to the requested setup does not alter the game's database or the package's controller resources. Treat an override that differs from the package setup as a sensitivity study.

### Race strategy

Run `strategy track.zip --game DIR --complete-roster --directory NEW --human` to compute measured brake settings, VP, fuel, tyres and race energy in one pass. `generate --strategy` uses the same path. A class or team filter produces a partial set of fragments. Omit `--complete-roster` when filtering. Profiles need compatible per-team PKG templates. Calculations use the decoded, newly serialized VP timestamps.

| Output | Scope |
| --- | --- |
| `.fuel_burn_granular` | Cumulative fuel mass, 500 stations per native state |
| `.ers_use_granular` | F1 battery energy curves in joules, including harvest and deployment |
| `.ers_boost_data` | F1 energy selections and valid Main ch0 corner references, with inherited coast distances disabled |
| `.tyre_wear` | Wear progression by compound, mass, difficulty and starting wear |
| `fuel_database.ops.json` | Proposed operations when the entire fleet and a unique positive centreline length are available |

The last file is an intermediate plan. Review the report before use. The generator does not apply database operations to the installed game. The plan includes fields needed when creating new datasets. Editing an existing package requires preserving unrelated settings. Partial runs cannot create fleet budgets. The safety cars have no VP or race strategy outputs.

`report.json` includes the database distance, per-lap fuel, energy extrema, wear groups, suspension diagnostics, curve units and row selections. A displayed curve represents the indicated native row. It is not a prediction of which mode the game will choose. File equivalence and model accuracy are separate questions. Confirm race length, starting fuel, tyre life and energy behavior in controlled runtime tests before using the results competitively.

For a verified standalone ZIP or an in-memory dry run, see [Exporting a Swofty track](EXPORT.md).

### Automation, progress and cancellation

For synthetic physics comparisons use [`f1-ai experiment`](PHYSICS_LAB.md). `f1-ai models` lists explicit lateral model choices for experiments and main profiles. Other calculations keep their existing force law.

Run `f1-ai games` to see implemented adapters. The offline package commands accept `--game-id f1_25`. Select a supported installation with `--game DIR` and check its version and capabilities with `detect DIR`. Repeat detection after any update.

Commands write one JSON result to stdout. Use `--human` to show a compact summary and `--out run.json` for the detailed local result. Use distinct, new filenames in existing directories outside the specified game installation. Existing packages, reports, output folders and diagnostic archives are never overwritten. Invalid options and execution errors produce a final JSON error on stderr.

| Exit code | Meaning |
| --- | --- |
| 0 | The requested task completed. Check the reported scope and status before drawing conclusions. |
| 1 | At least one validation check failed. |
| 2 | Invalid input, missing dependency or processing error. |
| 3 | A trajectory, [pit audit](PIT_CLEARANCE.md) or physical export gate was rejected. A valid review report is available. A blocked export creates no package. |
| 130 | Cancellation or keyboard interrupt. |

```powershell
f1-ai generate track.zip --game DIR --mode measured --class f1_2026 --team ferrari --progress --cancel-file stop.flag --out run.json --diagnostics issue.zip
```

Add `--log run.txt` or `--log run.log` for the private text log. For example, `f1-ai apply track.zip --verify-only --log run.txt --out run.json --diagnostics issue.zip` checks the result in memory. All filenames must be new and distinct. A failed calculation after path checks can still create the requested log and diagnostic. Invalid arguments, failed preflight and cancellation leave no log file. Check stderr for the JSON error.

The `run_log` object uses schema `run-log/1`. Its `issues` list gives severity, stage, code, detail, next action and any vehicle or locations. `counts.info` includes the compact `timeline` entries. The full result contains the timeline and individual events. The human summary omits the timeline. For track export, `output` distinguishes a verified copy (`verified`), a memory check (`memory`), a blocked save (`blocked`) and a folder that needs checking (`check`). A cancellation is informational. Use the existing exit codes for automation.

With `--progress`, stderr carries one JSON event per line. Each event includes elapsed seconds, a stage identifier and a label. Vehicle-specific checkpoints can include a vehicle key. Counts belong to the current stage and can restart for a second pass after a repair. A zero total denotes an indeterminate stage. The local result also contains the event sequence. The cancellation signal is a file created by the caller. A pre-existing signal stops the job before calculation. The caller owns its removal. Active native calls can take time to reach the next checkpoint. Publication is the final checkpoint. Once it starts, the program finishes the write. Never terminate the process to cancel an export. If an unrelated disk error occurs after publication starts, inspect the output before retrying.

An explicit `--backend casadi` requires an importable solver. Check convergence, the backend actually used, the solver status and the line review separately. With `auto`, the solver may select a fallback. Only a verified solver result counts as evidence for that backend.

### Inspecting native clocks

Use `--plot-data` with `inspect`, `validate`, `generate`, `strategy` or `export` to include additional local plot data. Inspection can show main gate positions without requiring a complete calculation. Gate references outside the main cycle have no inferred main distance. Profile deceleration bands use a longitudinal acceleration below −1 m/s². They are distinct from native brake markers.

A native comparison uses the same VP header in the original and generated data on both routes. The displayed row uses the lower median mass among dry race rows near nominal efficiency, difficulty and grip with ERS mode zero. With no such row, the first available state is explicitly identified. Each plotted speed is the interval distance divided by the difference of the two serialized timestamps. Main distances follow the native lookup mapped onto the physical line. Pit intervals use the open `pit_1` axis at 5 m spacing. The displayed final timestamp belongs to that row. The summary lap time is a separate median over representative clocks. Safety vehicles have brake settings only.

### Private reports and support

The local JSON may contain geometry, vehicle identifiers, native hashes, timings, private paths in error descriptions and performance curves. Keep it local. A diagnostic ZIP is created only on request. It contains `diagnostic.json` and `summary.txt` from the same restricted set of version identifiers, game build fingerprint, operation, status, timings, counts, residuals, solver fields and approved stage, output, severity and issue codes. It omits free text, event labels, paths, track names, car names, telemetry, curves, archive contents and raw exceptions. Review both entries before sharing. Nothing is sent automatically.
