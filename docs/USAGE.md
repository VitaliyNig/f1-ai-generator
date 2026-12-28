# User guide

A ZIP must contain root-level metadata files named swofty.json and manifest.json. The preview accepts schema 1 track packages declaring f1_25, a track code and a single unambiguous layout in the named ERP. Multi-layout bindings, ZIP comments, encrypted files and unsupported codecs are rejected. Work on a copy from a trusted source.

- `inspect` counts resource types and reports missing geometry. It checks hashes for the selected BXML resources. It does not certify every fragment.
- `validate` checks the main link cycle, gate references, lane geometry and presence of required resource families. This limited check cannot authorize export.
- `profiles` uses installed VTFs in common-first order. Repeat `--class` for f1_2025, f1_2026 and f2_2025. Omit it for all available classes. Select `--team ferrari` or leave the filter unset. The installed roster can include entries without matching packaged controllers.
- Fuel is fixed mass in kg. Grip is a positive multiplier. Pressure is relative to reference atmosphere. Missing manifest values fall back to medium wing and pressure ratio 1 with a warning. Supply `--pressure` and `--wing` to override. The calculation uses measured gate positions, racing offsets and unverified crossfall estimates without native TRN certification. Active aerodynamic zones are disabled in this workflow.
- `--qualifying` finds a common feasible power fraction and records deploy, recovery, store and convergence evidence. F2 reports no hybrid allocation. Check the feasibility flag.
- `--pit 20 60 65` supplies cap, fork and join speeds in m/s for a what-if case. Use the actual appropriate values. The pit solver samples pit_1 on the 5 m grid and maps the limiter from knot fraction to arc distance. Its cap check is discrete. This experiment cannot replace per-class database and 910-row verification.
- `optimize` returns the imported and minimum-curvature candidate lines in metres. It does not apply offsets to a track. The candidate still needs TRN, tyre, white-line, opponent and connector checks.
- `telemetry lap.csv lap.json --car f1_2026_vehicle_package/ferrari` expects distance_m,speed_mps, strictly increasing distances, one lap, SI and matching origin. MAE and RMSE are sample weighted. Align conditions separately. No live capture is started.
- `benchmark --out baseline.json` and `compare baseline.json candidate.json` operate on synthetic reports. Use identical machines and versions.

Commands emit JSON by default. Exit 0 means the requested calculation completed, 1 means a failed check, 2 means invalid input or another error. The GUI invokes the CLI in a child process. Cancel stops that process. Orange means decreasing speed. Logged braking intervals use the more restrictive acceleration threshold in the report.

If the setup changes, repeat detect and re-run analysis. A diagnostic ZIP contains only version, operation, timing, error type, build and aggregate solver information. A full JSON report contains local geometry and performance data. Do not upload it without clearance.
