# RFC 0003 · Installed reference measurements

Registered before the cohort comparison. Development inspected the installed table
shapes, the section markers and a Monza reconstruction. Existing production fits
already use some of this population. These are descriptive comparisons against
stored lookup tables. They cannot establish real lap pace or causal driver behaviour.

## Cohort and inputs

Use the detected F1 25 Steam 1.27 build, local database, native layouts, collision,
team VTF, AI controls, compound data and strategy templates. Record digests, selected
car and row, physics inputs, pressure, configured wing, limiter, measured surface
coverage and runtime. Keep payloads on the tester's machine. Run all layouts below
including reverses. The shorter default smoke cohort is Monza, Monaco, Suzuka, Spa,
Zandvoort, Bahrain, Silverstone and Singapore.

abu_dhabi austria austria_reverse bahrain baku
brazil catalunya hungaroring imola jeddah
las_vegas losail madrid melbourne mexico
miami monaco montreal monza shanghai
silverstone silverstone_reverse singapore spa_francorchamps suzuka
texas zandvoort zandvoort_reverse

Evaluate Ferrari and Red Bull in 2025 and 2026 plus the shared 2025 F2 car. The
full roster expands these to all ten and eleven race constructors and F2. Track
every requested combination, including unsupported data or failed runs. No dropping
an anomalous combination, using a replacement team or tuning per track.

## Paired evaluations

1. Reconstruct both brake tyre sets, both VP blocks and applicable strategy
   resources from the same input states. Require binary readback, preserved headers,
   a measured surface, strict increase in serialized clocks and the existing pit
   speed check at every overlapping interval with its FP32 rounding allowance.
   The installed pit clock can end before the last 5 m point. Generate the complete
   pit_1 axis in memory only, compare its common prefix, record both widths. Preserve
   the strict original width requirement for user exports.
2. On each main VP row measure time at the last stored station and raw 5 m interval
   speed. Group errors by compound, with a matching common-prefix check for pit_1.
   Report counts and signed bias, mean absolute, root mean square and largest
   absolute errors. Compare brake marker modes, explicit caps and modifier rows by
   identity. Exclude the 1000 unconstrained sentinel from speed statistics. Check
   fuel (kg), energy use (MJ) and end wear (percentage points) on matching native
   axes. Separate end from within-lap residuals and preserve deployment checks.
3. For each compound select the row nearest the car's base mass at efficiency 1,
   difficulty 1, undamaged, ERS category 0, grip 1 for slicks and 0.6 for wets.
   Resolve ties by original order. Compare the reconstructed VP and three separate
   flying-lap QSS solves (reference/1, projected/1 and bounded/1) using the same
   inputs, head-to-physics mapping, grid and output stations. Apply the adapter's
   active aero rules. QSS lacks the production controller pipeline. Never ascribe
   the VP-to-QSS delta to a single force law. Check equality of numerical output
   hashes across repeated QSS solves. Do not select the best repeat.
4. For these six comparisons per vehicle plus two production comparisons, compute
   interval speeds from a three-interval mean duration with edge extension.
   Map the main lookup axis onto the measured line by the adapter's station
   convention. Use interval midpoints for peak, longitudinal acceleration
   (change of squared speed over twice the travel) and lateral acceleration
   (squared speed times signed horizontal curvature). Project the two fractional
   main TrackSpace sector cuts onto the line in 3D and split the available clock.
   Endpoint time is a prefix proxy and contains no extrapolation across the seam.
   Report corner speeds at paired entry and exit gates and at the reference minimum
   inside that window. Count missing or out-of-coverage windows explicitly.
5. Define braking episodes as contiguous intervals below −1 m/s², matching
   the existing diagnostic threshold. Pair by descending overlap in metres,
   once per episode, with index tie breaks. Report unmatched episodes on both sides
   and onset, end, length and peak deceleration residuals on pairs only. No
   inference about throttle cuts or actual pedal position.
6. Hold one circuit family out, pairing forward and reverse variants in a fold.
   Estimate only a constant speed offset from the median of the other families'
   mean biases. Report the held-out raw and corrected speed RMSE without modifying
   the solver. Repeat with training from other classes only. Equal weights within
   each family and then across families. This tests offset transfer only. Neither
   the installed references nor the production calibration qualify as blind data.

## Decisions and uncertainty

Positive bias means generated minus installed. Smaller absolute error relative to
the stored axis means closer numerical agreement. No practical improvement or
regression threshold is established for these proxies. Show all signs, tails,
per-case losses and missing cells. Time quantization, 5 m spacing, differentiation,
marker projection and interpretation of the original controller limit accuracy.
Record maximum projection residual, sampled extent and clock precision. Do not
classify the stored game clocks as ground truth for physical forces. A functional
failure, inconsistent repeat or generated safety violation fails the corresponding
check regardless of time gained. Incomplete panels cannot establish transfer.
Passing structural checks still leaves game behaviour, energy recovery, traffic,
reliability, tyre stint forecasts and promotion of experimental physics unresolved.
The production baseline stays fixed. Review requires an independent dataset and a
separate decision before any calibration or default change.

## Coverage addendum, before model comparisons

A geometry-only preflight located 27 missing classified hits over five layouts.
An invalid bank observation is different from a measured zero. Keep the primary
measured-surface panel strict. An optional `--include-partial` panel retains
the present solver's neutral numerical fallback on missing stations, with exact
counts and indices, and evaluates the same metrics separately. No motion is
exported. Never pool partial with full coverage, transfer any offsets from it,
or call that panel a structural pass. When the measured panel is incomplete
report descriptive folds with the number of eligible families and flag incomplete
transfer. Hard failures and unsupported cells stay in the report. Do not patch
the collision, substitute heights, move the route or relax any guard.

## Input identity addendum, after the three-layout smoke run

A smoke run on Monza, Melbourne and Zandvoort Reverse and a header census found
21 mismatches in the input population. Eleven templates carry an additional
unaddressed brake marker on a reverse layout. Ten lack one resolved brake
marker and use a main row width incompatible with both supported station axes.
Both are input compatibility failures, including when a diagnostic reconstruction
succeeds. The in-memory diagnostic may construct the target brake roster from
the current layout and retain the original table's row metadata, only scoring
common marker IDs. Compare no profiles or strategies across mismatched main
axes. In that case compute a separate reconstruction with the full physical
station count and the original row identities, and retain its counts, hashes
and safety checks only. Keep failures out of transfer training. Preserve
the same rules for all layouts and all teams. The normal package path must
still reject missing or extra markers and incompatible widths.

## Wear endpoint addendum, before the full cohort

The complete installed strategy validation identified two native wear curves
whose final progress and ending wear pair is repeated exactly. Record these as
input failures. For diagnostic continuation only, collapse identical repeated
terminal pairs at progress 1 in an in-memory copy, validate the entire decoded
table again and record both digests. Never infer a different value, fix a
decreasing interval or remove an interior duplicate. Preserve the package
validation rules. Keep failed cells and their metrics visible separately.
