# Measurement rules

Every comparison names the build, inputs, implementation, condition, scope and limitations. Store SI units unless the column names a different unit. Installed profiles and aligned SI laps use generated minus reference. The recorded AI cohort uses observed minus model. Read the sign field before combining telemetry. A positive time difference is slower. Mean absolute error (MAE), root mean squared error (RMSE), signed bias and the largest absolute error are independent quantities. Smaller absolute error means closer agreement with the specified source. A lower time or a better mean cannot excuse a violated constraint.

## How to decide

**Exact** requires zero change on the same inputs and computational environment. It applies to preserved bytes, identities and registered numerical refactors. **Bounded** uses the named physical constraint or an arithmetic bound. **Descriptive** means a practical effect threshold and allowable regression have not been established. Keep all losses visible. The decision stays Inconclusive until a separate reviewed experiment fixes both limits, estimates uncertainty and reproduces the effect on held-out data. **Not Tested** means the required observations are unavailable. **Not Applicable** is reserved for a measurement that has no meaning in that scenario.

## Numerical and physical checks

| Metric and method | Reference and unit | Rule and uncertainty |
| --- | --- | --- |
| Output integrity, SHA-256 and exact readback | Fixed inputs, metadata, scope and untouched archive fragments | Exact. A mismatch fails regardless of lap time |
| Speed, load, time and position convergence | Six classic controls and [21 physics scenarios](PHYSICS_LAB.md), m/s, N, s, m | Exact for deterministic refactors. Compare analytical results using the prescribed binary64 error bounds and a cycle residual below 10⁻⁵ m/s |
| Normal load and excess lateral force | Independent banked point mass or analytic floor, N | A nonpositive normal load fails. A new demand excess beyond the combined 64-epsilon load allowances fails the registered model comparison |
| Resolution and convergence | Repeat output hashes, 5 m and 2.5 m samples, change in lap s and speed m/s | Exact for identical repeats. Refinement discrepancy is descriptive. Smaller errors and stable convergence are desirable |
| Solver time, memory, reliability and scale | Per-solve wall time, process peak bytes, completed runs per requested case | Record median, range, dependency versions and hardware. Report failures per attempt and fallback use separately. Descriptive without a repeatable reference machine |

## Line and native profiles

| Metric and method | Source and unit | Rule and uncertainty |
| --- | --- | --- |
| Length, curvature, curvature change | Sum 3D segment lengths, signed curvature and adjacent differences over distance, m, 1/m, 1/m² | Descriptive at the specified mesh. Refine the mesh before claiming better smoothness. Count unresolved line changes separately |
| Physical and sporting limits, obstacle clearance | Native road and signed lane margins, wheel and barrier tests, m and violation counts | No new breach. A missing boundary, unresolved contact or unmeasured obstacle is unverified. A sampled corridor cannot bound all points between samples |
| Wheel support and pit junctions | Classified contact probes and branch checks per route, counts, segment dot product and limiter position | Reject invalid transfer, missing support and backward junctions. Preserve branch locks. No inference from elapsed time |
| Lap and sectors | Measured laps or integrated elapsed time, s | Report end-of-table proxies separately from complete laps. Project two main TrackSpace cuts in 3D and interpolate the available clock. Report projection distance, end station and timestamp resolution. Descriptive |
| Speed, peak, longitudinal and lateral acceleration | Installed VP or independent telemetry, m/s and m/s² | All-row clocks use unfiltered 5 m intervals. Anchor speed divides travel by elapsed time over three adjacent intervals with edge extension. Use changes in squared speed over twice the distance and signed horizontal curvature times squared speed. Descriptive, sensitive to clock quantization |
| Corner entry, apex, exit | Paired main gates, m/s | Interpolate at both gates. Choose the minimum of the reference inside the window and compare at the same sample. Count uncovered windows. Descriptive |
| Brake events, distance and deceleration | Matched intervals below −1 m/s², m, m/s² and counts | Pair once by largest overlap. Report start, end, length, peak deceleration, missed and extra episodes. The threshold defines an event, never an improvement threshold. False lifts need pedal data |
| Marker identities, cap and modifiers | Both native tyre sets, IDs, m/s and dimensionless modifiers | Exact roster for export. Compare caps only when finite and constrained. Pit verification allows half an FP32 ULP at each clock endpoint. Check every overlapping interval |

## Race and strategy

| Metric and method | Source and unit | Rule and uncertainty |
| --- | --- | --- |
| Fuel and deployment by location and at the end | Corresponding native rows, 500 cumulative samples in kg and MJ | Exact native axes and record counts, no decreasing fuel burn. Report within-lap and endpoint errors separately. Deployment delivered above the operative limit fails. Requested and delivered work differ |
| Recovery, allocation and race distance | Paired battery, fuel and lap observations, J, kg, laps and km | Verify store, category and tank constraints. Actual recovery, race finish fuel and strategy accuracy are Not Tested without valid stints |
| Wear | Native wear at original progress coordinates and shared endpoint, percentage points | Preserve metadata. Interpolate only inside the common domain. Require increasing progress and nondecreasing wear. Final states already at full wear are counted separately. Multi-lap prediction needs telemetry |
| Qualifying | [Matched AI records](TELEMETRY.md), paired time in s, repeat spread and sign test | Apply the predeclared repeat and multiplicity criteria there. Exclude mismatched conditions and keep failed windows. A shared session limits independence |
| Race behavior | Controlled, matched game sessions with complete event, classification and motion capture | Report valid laps, spread, excursions, collisions, spins and unwarranted slowdowns per vehicle-lap. Track pit completion per visit, traffic gaps in s and finish fraction per start. Require paired long runs and incident review before setting effect limits. Not Tested by the offline suite |

The schema and the selection rules for installed profiles are in [the reference guide](INSTALLED_REFERENCES.md). Evidence about an approximation applies only within its tested scope. No measurement here certifies an unobserved game version.
