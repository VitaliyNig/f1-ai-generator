# Static pit clearance

Use **Pit clearance** to inspect body, wheel, steering and track-volume constraints before preparing a track. A faster [pit speed profile](USAGE.md) cannot resolve a physical conflict.

```powershell
f1-ai pit-audit $track --game $game --out current.json --human
f1-ai pit-audit $track --game $game --repair-pit --plot-data --out proposal.json --human
f1-ai pit-audit $track --game $game --fit-pit --plot-data --out fitted.json --human
f1-ai export $track --game $game --repair-pit --require-pit-clearance --verify-only --out strict.json
```

The Python installation needs the `pit` extra. The local Windows folder includes the ray tracer. Run `.\f1-ai.exe --check-pit` to check a hit and a miss without game data.

The first command measures the original pit route, including the influence of its two main control gates. The second tests a possible entry or exit link and a missing yield interval in memory using the [export checks](EXPORT.md). Neither command writes a package. A rejected physical check returns code 3 with a readable report. Exit 2 indicates a processing error, such as a missing or invalid input. Select **Track** to locate on-line findings in red and additional margin checks in amber. Use **Checks** for steering, grouped segment IDs and individual causes.

## Inputs and measurement

Use one supported Swofty track, its native AISplineData, TRN collision, TS volumes and VPTimes roster, and the matching local handling files. The pit axis uses all the waypoint channels to determine the common sampling density. Each native cubic keeps its two one-sided endpoints. The 0.2 m upper step and repeated knots mean that counts are neither lengths nor collision events. This axis is separate from the 5 m `TrackSpace/pit_1` clock.

| Check | Measurement | Passing condition |
| --- | --- | --- |
| Body | A rectangle extending 1.01 m on each side, 3.15 m forward and 2.55 m back with a single 0.30 m horizontal reserve | All 15 floor probes and the centre have support. No separating-axis test finds an intersecting wall or raised obstacle across the measured support range plus 0.05 to 1.20 m. |
| Tyres | Full authored projections over toe and steer, with a grid step of at most 0.10 m | All required materials are present. Residual height span at most 0.05 m after detrending a grade of up to 16% or confirming [smooth banking](#smooth-banking). Neighbour steps are limited to that grade plus 0.0325 m. Numerical allowance 0.000001 m. |
| Volumes | Three extruded bands per TS volume, each bounded by six planes and a spatial box | The body probes stay in the union of routes in all poses. The nominal centre stays inside pit volumes. |
| Steering | Minimum planar radius over the continuous local cubics | At least the worst authored axle radius times 1.15 plus the selected half-width. A straight has no finite minimum radius. |

A wheel-grid sample with no raw hit can be inferred only from eight hard hits on a 2 mm ring with a height span at most 5 mm. An existing hit keeps its material. The seam counter includes repeated poses, wheels and unique geometries. Model-based wheel centres can differ from the authored centres. The tests use static poses and cannot establish controller tracking accuracy, suspension contact, behaviour in traffic or in-game safety.

## Paved pit surfaces

F1 25 adapter 0.14.0 uses `pit-pavement/1` for PIT inspection, automatic fitting, readback and the strict export check. On a slope, the high end of a continuous paved road can intersect a horizontal box measured from the lowest floor ray. Earlier versions counted some of those overlaps as obstacles and rejected the same material under a tyre.

- A tyre can use a paved runoff face (`DDT+`, `DDTC`, `DTAC` or `SDTE`) when a chain of full 3D edges connects it to a conventional hard surface. A shared point alone is insufficient. Every admitted face has a grade of at most 16%. The winning raw hit keeps its material. Unconnected faces and unknown surfaces keep the previous treatment.
- The body calculation fits a local road plane to all 15 floor probes and the centre. Any missing support, grade above 16% or residual over 30 mm retains the original obstacle test. Only a connected paved triangle that remains below 30 mm above that plane throughout the relevant footprint can clear a previous cap hit. The full reserve and the centred car are tested separately.
- A raised edge, void, tyre height step, wall, TrackSpace fault or steering violation can still block a strict export. Gate relocation retains the existing road-only projection check. The Main route, driving permissions, grip and pit speed are unchanged.

The report records `settings.pavement`, the total connected mesh faces in `surface.connected_paving_faces` and the number of direct tyre-grid hits on those faces in `centred_paving_samples`. The latter includes repeated rays across wheels and distinct vehicle geometries. It is not a count of repaired positions. See [the validation protocol](../research/0006-pit-pavement.md) for limitations.

## Smooth banking

The usual tyre grid limits grade compensation to 16%. A continuous bank can exceed this across the width of a tyre. For a failed span on such a cross slope, `pit-bank/1` rechecks every grid point against an independent road plane. All 15 floor probes, the centre and the tyre grid need direct asphalt hits without seam inference. The plane must fit the body probes within 30 mm and the tyre within 15 mm. Longitudinal grade stays within 16%. The lateral unit vector must retain a horizontal component of at least 0.9. The original adjacent-step limit still applies in world coordinates, including on banked roads.

The count `centred_banked_grids` records centred wheel grids that passed this additional physical check. A positive count does not certify the other wheels, the full footprint or the steering radius. Kerbs, holes and unknown surfaces cannot use the bank correction.

## Reading the result

This inspects the route along the pit lane. The test does not simulate the pit crew, service times or entry into an individual pit box. A station is counted once even if multiple checks flag it. A long cluster can come from one obstacle.

Read `pit_clearance.diagnosis` (schema `pit-findings/1`) before acting on the strict result. The first matching row owns each flagged station. These three counts sum to `axis.axis_faults.count`.

| Field | What triggered the check | What to inspect |
| --- | --- | --- |
| `on_line` | Centred car, no extra horizontal body clearance. Includes full authored tyre projections, floor support, pit centre and track-volume probes. | Check the listed distances, route volumes, surface and barriers first. |
| `reserve_only` | Centred car flagged only with the 0.30 m clearance reserve. | Check the available space. This alone does not establish a collision. |
| `tracking_only` | Centred checks pass including the reserve. Only a lateral offset or a heading change flags the sample. | Review room for tracking error near walls and seams. |

The strict body test can stop at an obstacle in the clearance reserve before reaching a wheel test. Read `on_line_causes` in the diagnosis and each section for the separate centred checks. For example, an obstacle may affect the reserve while a tyre projection accounts for the centred finding in the same section. Correct the indicated cause and repeat the check before adjusting barriers.

The tyre calculation still bounds the complete projection over steering and toe. `on_line_causes.projection_only` counts stations where only this tyre check raised a centred finding and every authored wheel centre had a hard-surface witness. These stations are included in `on_line`. A hard centre alone cannot prove full contact. Other cause counters may overlap.

Steering is checked separately. `model` means the radius falls below the vehicle-model minimum. `reserve` means it meets that minimum but misses the planning target. `clear` means it meets both. Steering does not add to the number of flagged stations.

**Run log** reports a completed inspection as a warning when the model flags the line and as information when only the margin is missing. For compatibility the strict physical result remains `Rejected` with exit 3 in either case. A refused export remains critical. Strict mode still tests all nine poses, the full reserve and the planning radius. Automatic fitting continues to use the full test.

With `--plot-data`, `pit_on_line` is a subset of `pit_faults`. The latter contains every strict finding. The map opens on a centred issue first when available. `locations.sections` uses contiguous failed sample runs, so a clear stretch between two findings on one cubic is no longer included in their reported extent.

- `pit_clearance.axis.axis_faults` is the union of physical, volume and centre failures. The groups are inclusive ranges of one-based cubic segment IDs. Interior counts exclude the three end segments on each side. The interior SHA-256 values allow independent comparison of stations and masks.
- Nine combinations of lateral displacement and yaw include zero and both signs. The first failing pose ends the physical check for that station. Body failures take precedence over wheels. Counts can overlap. `zero_pose` retests the centred footprint and tyres separately.
- A junction proposal includes counts for each changed end on its own sample grid, the original radius test and unchanged samples. The unchanged cubics must have identical positions and tangents. A newly failing junction or loss of steering feasibility blocks export. A lower total on a changed grid cannot establish improved safety.
- `--tracking-tier street_narrow` uses 0.25 m and 4 degrees, `narrow` uses 0.50 m and 6 degrees, and `standard` uses 1.00 m and 10 degrees. The corresponding half-widths are 0.10, 0.15 and 0.25 m. These are explicit planning assumptions.
- `--steering VERY_HIGH` checks a conditional steering upgrade only. The default `DONOR` reads the base vehicle. `--shoulder ONE_WHEEL` allows one tyre on grass with a nearby same-deck hard witness. The default `PAVED` requires all four tyres on hard surfaces. These options never change the car or the export policy.

## Automatic fitting

[Calculate and apply all](APPLY.md) attempts a bounded pit correction after the main line has been accepted and before rebuilding AI. To preview that part alone use `pit-audit --fit-pit`. This includes the eligible junction repair and enforces the export policy of `street_narrow`, `DONOR` and `PAVED`. The `--keep-pit-line` option on `apply` disables movement of exclusive pit controls. A necessary entry, exit or missing yield correction remains independent.

The search examines cross sections at failing samples, keeps connected passing bands with a margin and fits a smooth lateral shift. The maximum is 1.5 m, further limited by the authored race and track boundaries. The solver leaves the shared gates, garage geometry, barriers, the collision mesh, TS volumes, the limiter and the separate pit clock untouched. It measures the new height and local cross slope from the road and preserves the authored plan-view positions of the other waypoint channels to within 1 mm.

Each control affects up to four adjacent native cubics. Every affected interval must have a passing continuous steering bound and no failing station in nine poses after binary readback, at least at the input sampling density. The final axis is measured again. Unchanged intervals must keep their exact positions, tangents and fault masks. The two connections must retain their steering feasibility. A failed trial stays out of the copy. A fixed endpoint, no usable cross-section, a discontinuous surface or a tight steering bound can prevent a correction.

| Value of `pit_correction.status` | Interpretation |
| --- | --- |
| `AlreadyClear` | Both physical and steering checks passed before fitting. |
| `Corrected` | Accepted changes and a passing final audit. |
| `Partial` | Accepted local changes. Other sections still need work. |
| `Unchanged` | No verified correction. The bounded search does not establish infeasibility. |

Read `pit_correction.baseline` for the post-junction starting point. `proof` records affected gates, segments, measured shifts and the readback evidence. `pit_clearance.locations` gives approximate distances along `pit_1` or segment IDs if that mapping is unavailable. The map uses the original audit sample indices. An unresolved tyre surface means at least one tyre probe could not confirm a usable road height. Inspect the collision deck and its seams. For centre failures inspect pit volume coverage. For wall failures inspect the footprint and barriers. Radius and distance from entry are separate measurements.

## Export policy

The exporter measures the minimum tier with base steering and paved shoulders when the backend and TS are available. Missing TS or an absent optional backend yields an explicit **Inconclusive** notice. Invalid supplied physical inputs stop processing. The archive verdict covers integrity and resource checks. The pit verdict appears separately in the report, including for inherited problems.

Use **Require paved pit clearance** or `--require-pit-clearance` to block any negative or unavailable pit verdict before opening a destination. In this case the operation returns **Rejected**, names the blocking check in `export_blocked` and creates no package. Review original data before use. Clearance approval alone never certifies a track for driving.
