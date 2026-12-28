# RFC 0002 · Bound the projected lateral demand

Proposed, experimental, opt-in. The original implementation, tests and rejection are preserved in 52dfe0a. This experiment extends RFC 0001. It cannot change a production default or controller output.

## Why run this experiment

The five-step recurrence in projected/1 can approach equilibrium from above. Its positive and held-out banks overshoot by 0.170101 N and 0.155561 N. Simply raising the global iteration count would change other callers. Adding a local force constraint may remove the excess without improving other errors or changing already feasible synthetic solutions.

## Hypothesis and implementation

Keep the projection and five iterations. At every station use the actual mass m, projected curvature k, raw normal load F(z) = A + Bz, z = v², positive grip factor M including the wheelbase term, load sensitivity h and reference load F₀. A includes normal gravity. B includes normal curvature and downforce. The scalar feasible margin in newtons is

```text
D(z) = M F₀^h F(z)^(1−h) − |m k z − m g cos(grade) sin(bank)|
```

For 0 ≤ h ≤ 1 and positive load, D is concave as a concave power of an affine function plus a negative absolute value. When D(0) is nonnegative, the feasible speeds from zero form an interval. Keep feasible results within the same 64-epsilon load roundoff convention. Where the proposed apex is infeasible, bisect the interval from zero to the proposed speed in squared-speed space and choose the feasible lower bound. Keep the existing crest floor. Reject an unsupported exponent or a station without a feasible origin. The subsequent sweeps may only reduce speed. This is a lateral limit at the supplied aero setting. Braking flap state, combined-slip floors, suspension, controller behaviour and terrain still require independent evaluation.

## Pre-registered outcomes

- Register bounded/1 alongside reference/1 and projected/1. Keep all 21 cases, measurements, five-step tests for the first two models and RFC 0001 thresholds. For bounded/1 on a circle, the analytical solution is the smaller of the five-step speed and the independent physical limit. Absolute speed error and actual excess force both remain visible.
- Repeat seven times on the same host. Require unchanged hashes on all 18 zero-bank controls and the already feasible adverse bank relative to projected/1. Require no positive excess beyond the existing force roundoff on either previously rejected bank. Require no excess at any other station in the suite. Require the projected/1 negative comparison to continue to fail.
- Probe missing feasibility at low speed, invalid exponents, steep crests, load sensitivity, varying grip and working-set cost. Test all production regressions. Use the same reviewed game inputs across models for full-track sensitivity. Any critical regression, fallback, missing evidence or systematically poorer agreement must be reported individually.
- A numerical pass is insufficient for promotion. Additional output comparisons on original circuits and paired telemetry would be needed. No new in-game runs are authorized. To roll back, remove the explicit model switch. Production algorithms never select bounded/1 automatically.

Run `f1-ai experiment --repeats 7 --model bounded/1 --out bounded.json`. Use the same repeat count with both earlier models. Compare each file to the reference, then compare projected/1 to bounded/1. Record the input fingerprint, revisions and failures for independent review.
