# Measured racing-line review

Use this review to find out whether a racing-line proposal survives transfer to native gate geometry. It reads a compatible local track and an identified F1 25 installation. It never writes into the source track or the installation. Neither a proposed line nor a review report is an accepted release.

## Run

```powershell
f1-ai trajectory $track --game $game --backend fallback --out fallback.json --human
f1-ai trajectory $track --game $game --backend casadi --out radau.json --human
f1-ai trajectory $track --game $game --transfer --refine-wing --out native.json --human
```

Choose new report names. Exit 3 means the proposal was rejected. The complete JSON is still available on stdout or in the selected output file. `--human` shortens stdout only. Check `status`, `checks`, `warnings` and `solver` before using any lap estimate. An inconclusive check has no positive evidence. Review results are diagnostic only. The original `export` command uses the existing racing line. Use [apply](APPLY.md) for a separate, jointly verified OCP and AI rebuild. It runs its own solver in the same transaction.

## Evidence required

- One unambiguous layout, a connected main route of 12 to 4096 gates, complete finite signed bounds, measured physics TRN, TrackSpace and native markup.
- The installed database supplies inherited pressure and downforce. Applicable package operations and overrides take precedence. Active aero is mapped from native markup and the main TrackSpace spline.
- Each of the three categories needs real local vehicle data. The representative set uses two F1 2025 cars selected by medium-wing aero coefficient (25% and 20%), the middle F1 2026 car by the same ranking (35%) and the first F2 car (20%). One available F1 2025 car receives the combined weight. The input report identifies missing vehicles. These are engineering weights, not a statistical fit to drivers.
- `--fuel` is mass in kg, default 40. It must fit the representative tanks. `--mesh` optionally sets a target of 32 to 1500 intervals. `--ipopt-seconds` limits solver CPU time. Preprocessing, independent verification and gate transfer take additional time. `--refine-wing` reports a fleet recommendation without modifying the setup.

## How to interpret the result

**Geometric preview.** The smaller `optimize` command works without an installation. It draws a minimum-curvature proposal with the imported racing limits. It cannot certify surface contact or forecast race pace.

**Continuous solution.** The F1 25 adapter constructs measured asphalt and kerb bounds, branch locks, surface normals and a periodic three-dimensional reference. The numerical core builds an adaptive mesh, a convex starting line and a forward/backward speed solution. When CasADi and IPOPT are available the solver can run Gauss–Radau collocation. If the nonlinear solve fails, the original guarded two-step solver and its warm start remain available. The response records the actual solver, iterations, objective stages, convergence and fallback. Explicit `--backend fallback` never requests IPOPT.

The solver returns a new XYZ position, lateral offset, normal, curvature and speed where available. Speeds are in m/s and lap times are seconds. Positive `laps.delta_s` means the candidate is slower. These are model estimates, not measured lap times.

**Native gate transfer.** With `--transfer` the adapter checks the pit branch stencils, projects proposed changes onto terrain and evaluates combinations of native sections. It repeats quality and pace checks on the actual resulting curve. The transfer evaluates material contact, wheel support, straight-line behavior, changes in curvature, class sensitivity and available fleet evidence. It may keep some or all original gates. Reuse of a terrain probe requires a matching fixed query and geometry.

The adapter encodes the candidate as BXML using the original fragment family, checks the accompanying TSMD where present, decodes the bytes again, and verifies the protected gates and the continuous world boundary strips. The report names the coordinate space in which boundary displacement was assessed. A partial transfer invalidates solver-only speed, curvature and fold certificates. They are reported as unavailable. Baseline issues on unchanged segments are recorded separately. A local gain on changed sections cannot clear a failed full-lap check.

The solver may converge and the transfer may identify a viable subset even when the final line fails the full-lap checks. A rejected line never replaces the existing route. Save the reports for further research. No telemetry, game assets or track geometry should be posted publicly without permission.
