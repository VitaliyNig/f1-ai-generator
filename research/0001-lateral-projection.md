# RFC 0001 · Lateral force on a bank

Proposed, diagnostic scope only. The reference is commit a8aee499f05a9640ef03abe931416844f03ae4b2 with the QSS 3D v1 default. No controller, optimizer, native export or calibration change is proposed.

## Question and scope

Can a projection of horizontal acceleration into the road plane reduce the known analytical discrepancy on a constant bank while preserving the original zero-bank results? The primary domain is a point mass, circular horizontal path, uniform gravity, zero grade, constant friction, adequate power, no aerodynamic load or mobile surfaces. Use dry and lower-grip controls. Neither model represents suspension and track compliance. Real-car scenarios are exploratory sensitivity measurements.

For positive bank φ toward the centre and horizontal radius R, the local normal load is m(g cos φ + v² sin φ / R). The required tyre-side force is m(v² cos φ / R − g sin φ). Equating the latter to μ times normal load gives

```text
v² = R g (μ cos φ + sin φ) / (cos φ − μ sin φ)
```

This derivation assumes a positive denominator and limiting slip toward the outside. The baseline uses 1 in place of cos φ in the denominator. The candidate changes only the coefficient of horizontal centripetal acceleration in the lateral tyre demand. It leaves absolute curvature for horizontal acceleration output, normal force, wheelbase correction and downstream geometry unmodified. Keep the existing five fixed-point steps from 42 m/s, crest floor, power map and directional sweeps. Finite recurrence error is measurable even for the candidate. A different number of iterations or a coupled suspension model would require separate evidence.

## Frozen tests and rejection rules

- For R = 80 m, μ = 1, use φ in {−0.12, 0, +0.12} rad. Add a held-out R = 130 m, μ = 0.72, φ = +0.21 rad case. Compare both models to the independent closed-form balance above. Report each maximum absolute speed error in m/s. Require smaller error on each nonzero bank by more than the combined arithmetic tolerances for the analytical claim. The zero-bank control must be bitwise identical on the same runtime.
- For each model compare the implemented five-step recurrence with its closed form x₅ = x* + b⁵(42² − x*), where x* is the squared speed for that model and b = μ sin φ divided by the selected projection factor. Use the existing synthetic gate of 64 binary64 epsilons times reference speed. This bound allows rounding in the finite calculation only. Independent physical errors outside the bound remain visible.
- Keep fixed analytical checks on a level straight under tyre-limited acceleration, capped braking and reduced grip. Use a summed roundoff budget proportional to interval count for integrating speed squared. Require directional changes in speed for added mass, reduced grip and added drag under conditions where the corresponding terms are active.
- Include a fast curve, tight bends, a narrow corridor, an elevation wave with crests, local low grip near an edge, repeated braking, a short finish interval and a speed-limited lane. Require valid lengths and times, finite arrays, positive load, speed-cap compliance, unchanged inputs, deterministic reruns, respected supplied corridor bounds and periodic residual below 10⁻⁵ m/s on closed paths. Fail on any numerical or safety regression. No time benefit can compensate.
- For a refactor, compare identical inputs, model version, runtime and hashes. Require exact array bytes and derived metrics. Repeat the timed solve at least three times. Report min, median, max, process peak memory if available and sizes. Do not rank timing changes on different machines or treat non-overlapping ranges as sufficient evidence.
- At level C, preserve the native regression and run explicit comparisons across classes, vehicle teams and different circuit types. Store hashes and diagnostics locally. Native clocks are comparative data with controller and calibration confounders. Report results per case, including losses. Use leave-one-circuit-out for any fitted speed residual. Do not tune a physical coefficient on validation results.
- At level D, claims would require independent repeated telemetry, matched controls and evidence about incidents, track limits, pit use and race completion. This RFC includes no game test authorization.

## Planned execution

Run `f1-ai experiment --model reference/1 --out reference.json`, then repeat with `projected/1` and `candidate.json`. Use `f1-ai compare reference.json candidate.json` from the reviewed checkout. Use deterministic inputs, record the recipe, resource hashes, environment and full revision. The alternative must be selected explicitly. Keep the implementation and comparison results for review even if the hypothesis fails. Revert to reference/1 by omitting the selection. Promotion to a default needs separate review and approval.
