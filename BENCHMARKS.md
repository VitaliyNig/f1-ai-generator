# Reproducing comparisons

Run `python -m unittest discover -s tests` and `python -m f1_ai benchmark --out before.json` on the reference checkout. Repeat on the candidate as after.json. Run the reference comparator with `python -m f1_ai compare before.json after.json`.

A covers contracts, bounds, native parsing, malicious archives, analytical limits and cold imports. B checks constant-radius, hairpin, high-speed, banked, reduced-grip and varying-curvature cases. Each run records three timings, speed hash, lap seconds, extrema in m/s, seam residual and analytical error. The gate requires identical hashes and lap times on the same runtime for refactoring. The 64-epsilon bound accounts for repeated floating point operations in the circle identity. It is not a real-world performance threshold. The physical comparison has its own status. Lower error and residual are desirable. Speed or lap time alone has no acceptance direction.

C requires reviewed code and local full-track data per game, build, track, class, team and conditions. Check per-zone brake distance, profile MAE/RMSE, sector times, geometry, wheel support, fuel, tyres, ERS, pit and resource hashes. D requires controlled repeated live stints, valid telemetry, completion, incidents, traffic and pit behavior. C and D are not provided by hosted CI. Measure timing dispersion, optimizer failures and fallback rates separately. Report Passed, Failed, Inconclusive, Not Applicable or Not Tested per metric.

Keep independent baseline, native, telemetry and analytical references. Separate fitting, development and holdout sets. Rotate omitted tracks and vary class, grip and mass. Include urban, high-elevation, kerb, wet and nonstandard layouts in private verification. Pre-register realistic tolerances using independent noise estimates before claims. Never average away a critical failure.

Record both commit SHAs, model versions, commands, seed when relevant, input hashes, OS, CPU, dependencies, initial state and timings. Keep raw resources local. Benchmark and threshold changes need independent approval.

## Extended level B

Use [the physics lab](docs/PHYSICS_LAB.md) for extended analytical, sensitivity, convergence and disturbance checks. Keep the original six-case benchmark for comparisons with early versions. The two schemas cannot be mixed. [RFC 0001](research/0001-lateral-projection.md) pre-registers the acceptance rules.

## Local installed panel

Follow the [installed reference protocol](docs/INSTALLED_REFERENCES.md) for measurements on a verified installation. The local report separates fully measured, incomplete and rejected inputs. Full runs include every team in the three measured categories. Aggregate scores, shared clock extents, analytical uncertainty and cross-class transfer use the [measurement rules](docs/METRICS.md). Keep reports private.

## Hosted runs

Both Linux runners use one OpenBLAS and one OpenMP thread, the Nehalem OpenBLAS target and a common libm CPU capability mask. The workflow disables optional NumPy CPU dispatch on both hosts using the dispatch list of the pinned wheel. Otherwise equal dependency versions can still produce different input bytes on two CPU families. The CPU policy applies to the hosted comparison. It does not establish exact cross-platform reproducibility.

Each proposed change runs against immutable control tests, the base suite and the candidate suite. Byte-identical files at the same relative path run once. A changed historical module runs alongside its replacement. An empty inventory, skipped check or repeated identity fails the suite.

The candidate runner sends four bounded base64 records to a new hosted runner. That runner checks the immutable control SHA, recreates the reference calculations, validates scope and revision and runs the pinned comparator in isolated mode. The **numerical-evidence** artifact has before, after and comparison JSON per protocol. The job summary lists 69 individual results, with six classic controls and 21 for each of the three force laws. A match for a law with a known physical error only verifies numerical reproducibility. See [physics lab](docs/PHYSICS_LAB.md) for the separate physical status.

PRs use their base SHA. Only the initial charter lacks executable code, so that comparison is marked Not Tested. Push and charter runs use the first compatible classic (b17e608) and three-law (b429f61) references. The comparator and test controller live at e3d2df9. Updating these pins needs explicit independent review.

Candidate reports are untrusted evidence. A public fixture can be replayed. A workflow change can bypass in-repository checks without enforced branch rules. Review workflow changes separately and repeat the experiment on an independently controlled holdout before promotion. Local installed-track measurements, asset access and live driving stay outside hosted workflows.
