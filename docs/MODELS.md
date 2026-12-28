# Model register

Evidence classes are Verified in a stated domain, Validated Approximation, Empirical, Experimental, Diagnostic Only and Unverified. A production caller can use an empirical model. That alone cannot increase its evidence class.

| Model | Evidence and scope | Computation and test |
| --- | --- | --- |
| QSS 3D v1 | Empirical on F1 25 1.27. Numerically checked on synthetic circles | Normal load uses mass times gravity projected on the surface, curvature times squared speed and aerodynamic load. Friction scales as the normal load ratio to a negative exponent. Five apex iterations, backward braking and forward drive. Check the crest floor, finite loads and periodic residual |
| Periodic line v1 | Experimental outside the host | Minimize weighted Cartesian second differences, length and higher-order regularization within box constraints. L-BFGS-B candidate only. Full solver uses a Darboux frame, Radau collocation, IPOPT and a separate two-stage fallback. Check convergence, bounds, wheel support and sensitivity |
| Aero and transmission v1 | Empirical | VTF wing polynomials, squared-speed forces, engine and gearbox lookup and cutoff. Controller and air-density effects require build-specific validation |
| ERS v1 | Validated numerically for store bookkeeping only. Live accuracy unverified | Integrate signed shaft work, charge limits and recovery efficiencies. Test zero capacity, budget clipping and cyclic seam. MGU-H recovery is an estimate |
| Suspension and tyre load v1 | Diagnostic Only unless explicitly consumed | Axle and roll demand, wheel reactions, setup curves. Test load balance, signed bank and missing data. No claim that every diagnostic feeds the profile |
| Native lane and controller radius | Build-specific implementation | Sample XYZ rescaled cubics and endpoint radii with the F1 25 clamp. Test ordered gates, closed seam and comparison against native resources |
| Native brake and VP synthesis | Binary equivalence on a fixed-geometry regression. Race behavior unverified | Three-class dry/wet envelope, per-car profiles, native corner windows, state-dependent QSS and FP32 pit verification. The supplied package provides marker identities and row axes |
| Fuel, tyres and ERS | Experimental, awaiting race telemetry | Measured VP drives wheel work and engine demand. The adapter writes native granular tables and checks the round trip. Fuel budgets use empirical margins and category caps. Tyre wear uses calibrated demand. The suspension report is diagnostic. ERSBoost retains template choices with zero coast distances. |
| Aligned speed and AI cohort v1 | Diagnostic Only | Sample-weighted SI comparison or a median across laps in 5 m bins. The optional constant offset minimizes training absolute error. Check distinct sessions, bin coverage and held-out losses. See [measurement protocol](TELEMETRY.md). |
| Paired qualifying v1 | Diagnostic Only | Matched AI drivers, independent run means, median gain and a conservative sign test. Conditions, classifications, line hashes and real installation status constrain interpretation. |

A measured discrepancy remains on the synthetic 80 m banked turn. At 0.12 rad and unit grip the current solver predicts 31.488446 m/s. Its finite recurrence agrees with the analytical evaluation within binary64 precision. The exact point-mass equilibrium differs by 0.129110 m/s. The current model omits the cosine projection of horizontal acceleration in the lateral term. Keep the negative result visible. Changing the production model requires an RFC and track checks.
