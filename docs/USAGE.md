# User guide

A ZIP must contain root-level metadata files named swofty.json and manifest.json. The preview accepts schema 1 track packages declaring f1_25, a track code and a single unambiguous layout in the named ERP. Multi-layout bindings, ZIP comments, encrypted files and unsupported codecs are rejected. Work on a copy from a trusted source.

- `inspect` counts resource types and reports missing geometry. It checks hashes for the selected BXML resources. It does not certify every fragment.
- `validate` checks the main link cycle, gate references, lane geometry and presence of required resource families. This limited check cannot authorize export.
- `profiles` uses installed VTFs in common-first order. Repeat `--class` for f1_2025, f1_2026 and f2_2025. Omit it for all available classes. Select `--team ferrari` or leave the filter unset. The installed roster can include entries without matching packaged controllers.
- Fuel is fixed mass in kg. Grip is a positive multiplier. Pressure is relative to reference atmosphere. Missing manifest values fall back to medium wing and pressure ratio 1 with a warning. Supply `--pressure` and `--wing` to override. The calculation uses measured gate positions, racing offsets and unverified crossfall estimates without native TRN certification. Active aerodynamic zones are disabled in this workflow.
- `--qualifying` finds a common feasible power fraction and records deploy, recovery, store and convergence evidence. F2 reports no hybrid allocation. Check the feasibility flag.
- `--pit 20 60 65` supplies cap, fork and join speeds in m/s for a what-if case. Use the actual appropriate values. The pit solver samples pit_1 on the 5 m grid and maps the limiter from knot fraction to arc distance. Its cap check is discrete. This experiment cannot replace per-class database and 910-row verification.
- [`trajectory`](TRAJECTORY.md) evaluates a measured three-dimensional OCP using the installed fleet. Add `--transfer` for the native gate and BXML review. The JSON separates solver convergence, the selected gate edits and whole-lap quality.
- `optimize` returns the imported and minimum-curvature candidate lines in metres. It does not apply offsets to a track. The candidate still needs TRN, tyre, white-line, opponent and connector checks.
- `telemetry lap.csv lap.json --car f1_2026_vehicle_package/ferrari` expects distance_m,speed_mps, strictly increasing distances, one lap, SI and matching origin. MAE and RMSE are sample weighted. Align conditions separately. No live capture is started.
- `benchmark --out baseline.json` and `compare baseline.json candidate.json` operate on synthetic reports. Use identical machines and versions.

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

Commands emit JSON by default. Exit 0 means the requested calculation completed, 1 means a failed check, 2 means invalid input or another error, and 3 reports a rejected trajectory with a valid diagnostic result. The GUI invokes the CLI in a child process. Cancel stops that process. Orange means decreasing speed. Logged braking intervals use the more restrictive acceleration threshold in the report.

If the setup changes, repeat detect and re-run analysis. A diagnostic ZIP contains only version, operation, timing, error type, build and aggregate solver information. A full JSON report contains local geometry and performance data. Do not upload it without clearance.
