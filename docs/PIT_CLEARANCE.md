# Static pit clearance

Use **Pit clearance** to inspect body, wheel, steering and track-volume constraints before preparing a track. A faster [pit speed profile](USAGE.md) cannot resolve a physical conflict.

```powershell
f1-ai pit-audit $track --game $game --out current.json --human
f1-ai pit-audit $track --game $game --repair-pit --plot-data --out proposal.json --human
f1-ai export $track --game $game --repair-pit --require-pit-clearance --verify-only --out strict.json
```

The Python installation needs the `pit` extra. The local Windows folder includes the ray tracer. Run `.\f1-ai.exe --check-pit` to check a hit and a miss without game data.

The first command measures the original pit route, including the influence of its two main control gates. The second tests a possible entry or exit link and a missing yield interval in memory using the [export checks](EXPORT.md). Neither command writes a package. A rejected physical check returns code 3 with a readable report. Exit 2 indicates a processing error, such as a missing or invalid input. Select **Track** to locate failed samples in red. Use **Checks** for steering, grouped segment IDs and individual causes.

## Inputs and measurement

Use one supported Swofty track, its native AISplineData, TRN collision, TS volumes and VPTimes roster, and the matching local handling files. The pit axis uses all the waypoint channels to determine the common sampling density. Each native cubic keeps its two one-sided endpoints. The 0.2 m upper step and repeated knots mean that counts are neither lengths nor collision events. This axis is separate from the 5 m `TrackSpace/pit_1` clock.

| Check | Measurement | Passing condition |
| --- | --- | --- |
| Body | A rectangle extending 1.01 m on each side, 3.15 m forward and 2.55 m back with a single 0.30 m horizontal reserve | All 15 floor probes and the centre have support. No separating-axis test finds an intersecting wall or raised obstacle across the measured support range plus 0.05 to 1.20 m. |
| Tyres | Full authored projections over toe and steer, with a grid step of at most 0.10 m | All required materials are present. Residual height span at most 0.05 m after detrending a grade of up to 16%. Neighbour steps are limited to that grade plus 0.0325 m. Numerical allowance 0.000001 m. |
| Volumes | Three extruded bands per TS volume, each bounded by six planes and a spatial box | The body probes stay in the union of routes in all poses. The nominal centre stays inside pit volumes. |
| Steering | Minimum planar radius over the continuous local cubics | At least the worst authored axle radius times 1.15 plus the selected half-width. A straight has no finite minimum radius. |

A wheel-grid sample with no raw hit can be inferred only from eight hard hits on a 2 mm ring with a height span at most 5 mm. An existing hit keeps its material. The seam counter includes repeated poses, wheels and unique geometries. Model-based wheel centres can differ from the authored centres. The tests use static poses and cannot establish controller tracking accuracy, suspension contact, behaviour in traffic or in-game safety.

## Reading the result

- `pit_clearance.axis.axis_faults` is the union of physical, volume and centre failures. The groups are inclusive ranges of one-based cubic segment IDs. Interior counts exclude the three end segments on each side. The interior SHA-256 values allow independent comparison of stations and masks.
- Nine combinations of lateral displacement and yaw include zero and both signs. The first failing pose ends the physical check for that station. Body failures take precedence over wheels. Counts can overlap. `zero_pose` retests the centred footprint and tyres separately.
- A junction proposal includes counts for each changed end on its own sample grid, the original radius test and unchanged samples. The unchanged cubics must have identical positions and tangents. A newly failing junction or loss of steering feasibility blocks export. A lower total on a changed grid cannot establish improved safety.
- `--tracking-tier street_narrow` uses 0.25 m and 4 degrees, `narrow` uses 0.50 m and 6 degrees, and `standard` uses 1.00 m and 10 degrees. The corresponding half-widths are 0.10, 0.15 and 0.25 m. These are explicit planning assumptions.
- `--steering VERY_HIGH` checks a conditional steering upgrade only. The default `DONOR` reads the base vehicle. `--shoulder ONE_WHEEL` allows one tyre on grass with a nearby same-deck hard witness. The default `PAVED` requires all four tyres on hard surfaces. These options never change the car or the export policy.

## Export policy

The exporter measures the minimum tier with base steering and paved shoulders when the backend and TS are available. Missing TS or an absent optional backend yields an explicit **Inconclusive** notice. Invalid supplied physical inputs stop processing. The archive verdict covers integrity and resource checks. The pit verdict appears separately in the report, including for inherited problems.

Use **Require paved pit clearance** or `--require-pit-clearance` to block any negative or unavailable pit verdict before opening a destination. In this case the operation returns **Rejected**, names the blocking check in `export_blocked` and creates no package. Review original data before use. Clearance approval alone never certifies a track for driving.
