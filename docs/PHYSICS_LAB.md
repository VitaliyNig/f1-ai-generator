# Physics lab

Use `f1-ai models` to see the registered lateral force laws, scope, units, evidence and known limitations. Select a model for one invocation. No configuration is saved. The default `reference/1` is unchanged. The research model `projected/1` changes the lateral term in tyre demand while keeping normal load and horizontal acceleration tied to physical curvature. Neither trajectory optimization nor package generation accepts a model switch. Selected profile settings participate in the cache key.

```powershell
f1-ai experiment --model reference/1 --out reference.json
f1-ai experiment --model projected/1 --out candidate.json
f1-ai compare reference.json candidate.json --out comparison.json --human
```

The desktop offers the same workflow under **Physics lab** and **Compare versions**. Save each run to a separate file. Use 3 to 20 timed repeats for both. Timing excludes scene construction and independent checks. The recorded peak working set includes imports, earlier operations and the process runtime. Peak memory is omitted from decisions. The command emits null if the operating system cannot provide it. Raw reports include the recipe, generated input and output hashes, configuration, dependency versions, platform, CPU information when available, method, repeat spread and implementation revision. A null revision means attribution is missing. Use a clean checkout or a verified preview for evidence.

## Reading the results

The numerical status covers repeatability, analytical recurrence, time reconstruction, caps, supplied boundaries, convergence, expected parameter sensitivity, load reconstruction and finite values. The physical status separately compares the computed speed with an independent equilibrium or straight-line solution. With no analytical solution the status is Not Applicable. Preserve any physical discrepancy or excess demand even on a numerical pass. Timing and the two-grid comparison are Inconclusive without pre-registered practical thresholds and additional samples.

For refactors, compare identical models and inputs on equivalent numerical runtimes. Output SHA-256 covers speed, load, interval acceleration, horizontal acceleration, timestamps, total time and cycle residual. Changed controls, missing cases, altered thresholds, mixed report types, incompatible environments or inconsistent results invalidate the comparison. Distinct models require exact flat controls. On banks, each change in speed error is reported separately from the excess of tyre demand over grip times normal load. Positive excess above the reference by more than combined arithmetic roundoff fails the comparison. Even an unopposed directional improvement is Inconclusive for model promotion.

## Frozen evidence

[RFC 0001](../research/0001-lateral-projection.md) fixes the hypothesis, controls and thresholds. The synthetic input families cover 21 cases. They include an open lane limited to 80 km/h at stations 95–445 m, a local grip reduction, a narrow asymmetric corridor, an elevation wave, fast and slow turns, a 0.1 mm closing interval and a 5 m to 2.5 m grid refinement. A grip disturbance does not prove kerb or wheel contact. The corridor check verifies its supplied box constraints only. Fast and technical scenarios prescribe curvature as a function of distance. They do not reconstruct a surveyed three-dimensional road.

The 80 m positive and adverse banks and the 130 m held-out bank compare a finite, five-step tyre recurrence to an independently derived force balance. On the first local comparison the absolute speed errors changed as follows.

| Case | Reference m/s | Projected m/s | Projected peak excess N |
| --- | ---: | ---: | ---: |
| Positive bank | 0.129110434 | 0.000308095 | 0.170101 |
| Adverse bank | 0.080382512 | 0.000589814 | 0 |
| Held-out bank | 0.487264027 | 0.000407231 | 0.155561 |

The comparison exits 1 with a Failed verdict on two cases. Both models reproduce their finite recurrences. The projection reduces all three speed errors but sometimes approaches equilibrium from the infeasible side. A smaller time or mean error cannot waive this excess. The separate technical grid control showed 0.077689 m/s mean absolute difference and 0.135557 s more time at the coarser step. These observations apply only to this synthetic protocol.

[RFC 0002](../research/0002-force-bound.md) adds an explicit `bounded/1` experiment. Where the projection exceeds the load-dependent lateral limit, it bisects the squared speed between a verified feasible origin and the proposed apex. The solver rejects an unsupported load exponent, an infeasible origin or an invalid normal load. It never raises an already conservative speed. On the two previously failing curves the residual falls to the floating-point roundoff level. The adverse-bank error remains. All three are local synthetic findings. Use the same repeat count when comparing files. Every alternative stays experimental.

For a separate uncalibrated sensitivity study, select `profiles TRACK --game DIR --model projected/1`. Only the single-car solve on the main path changes. Selecting qualifying energy or pit sensitivity with that law is rejected. Compare the same package, vehicle, grip, mass, pressure and wing. Treat game-specific results as exploratory. No demonstrated in-game improvement, release or change of production defaults follows.
