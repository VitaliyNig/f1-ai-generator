# RFC 0006 - Paved pit surfaces on F1 25 Steam 1.27

Status: adapter investigation. Review against the acceptance criteria before any stable promotion.

## Problem and hypothesis

A single upward TRN triangle can fail the tyre material check and the obstacle-box test even on a continuous paved slope. The legacy PIT model treats typed runoff as an unknown cap. Its axis-aligned vertical interval starts 50 mm above the lowest floor ray anywhere under the vehicle. On a slope, that interval can cut the same road near the high end. The Main adapter already distinguishes asphalt and concrete runoff from loose ground. Walls and rail caps cannot be inferred from a failed tyre probe.

A paved face should be considered for support only with geometric evidence of the same driveable deck. Test mesh continuity to known hard surfaces, limits on local grade and a road-relative height test. Keep the highest raw ray, identity of its source triangle, missing rays, the full authored tyre projections and all existing tyre step checks. Use SI units, Y up. Test both flat controls and graded copies, including disconnected patches, a stacked deck and a narrow raised obstruction. A positive control must not become clear. Broadening a global material list, accepting a centre ray alone, shrinking the car, reducing pose count or exempting an installed circuit cannot establish support.

## Protocol

- Use local licensed collision, native cubic, TS and 36 VTF witnesses per layout, including F1 2025, F1 2026 and F2. Use the same frozen comparison as the previous preview. The previous aggregate diagnostics on all 28 layouts are known. Withhold the new material-level measurements on validation groups until the rule is frozen.
- Assign alphabetically sorted unique circuit families to five folds by zero-based index modulo five. Reverse layouts stay with the original. Use folds 0, 2 and 3 for material diagnosis, fold 1 for development and fold 4 for final validation. No randomness. Keep the three separate integration packages for regression. No track IDs or learned coefficients at runtime.
- Measure strict, centred and cause counts on identical axes. Compare reached faces, steps and failure masks. Require fewer nominal and fewer strict flags in both development and withheld groups. Explain any regression per layout. Check stability against changes to the surface geometry. Retain the previous TS coverage, steering, wall, floor, tyre, pose and reserve constraints. Recheck native outputs against 99 fixed cases.
- Reject any rule losing a synthetic wall, raised cap, gap, sharp step, non-paved hit or independent volume failure. Keep the previous treatment where evidence is incomplete. Unknown materials, runtime contact, racing permissions, controller tracking and pit service are outside the claim. Sample counts are proxies, not ground-truth driving labels. Record unresolved causes and added cost.

Sources: [PIT protocol](../docs/PIT_CLEARANCE.md), the adapter's TRN material table, local geometry and [gate admission rules](0005-pit-and-driver-guidance.md). A separate experiment would be needed to change the tracking envelope, steering or tyre dimensions.

## Follow-up after the frozen pavement run

The first rule was frozen at `e3acc5c`. The held-out group retained 1,142 centred flags from 2,909. In one configuration 1,069 samples still failed the tyre height check despite the independently measured banking. Its historical result is retained. The official layouts are now development evidence for this **second** question. Do not count the same panel as a blind test of banking.

Can a smooth bank be distinguished from a step without changing the existing adjacent-height bound? Only consider a failed span on a high cross slope. Independently sample the floor at 15 body probes and the centre with no seam inference. Require direct asphalt hits at all those points and across the tyre grid. Use the existing gate orientation envelope (horizontal normal component at least 0.9), longitudinal grade limit of 16%, 30 mm body-plane tolerance and the 15 mm cross-slope consistency tolerance from gate projection. Require the tyre grid to follow this independent plane to within 15 mm and retain the original absolute adjacent-step guard and span test in the road frame. A local step or void must fail, even on a bank. Never alter steering or the position of a gate with this evidence.

Validate positive and negative analytic controls on signed grades and yaw, then repeat against the frozen pavement-only results. Separately withhold randomly generated bank/step pairs using seed 18731, with independent headings, widths and grade signs. Reject if a gap, step, wall, mismatched deck or non-asphalt bank gains clearance from this rule. This only addresses sampled support. A contact simulation and driving evidence remain open.

## Preview implementation

The connected-pavement rule reduced strict flagged samples in all three groups. On the first frozen holdout, they fell from 10,470 to 2,578, with 1,142 of these still flagged in the centred pose. Ambiguous materials and unmatched edges retained the prior treatment. The banking follow-up passed all 64 generated road pairs and retained rejection of the five fault variants per pair. Repeat the analytic cases with `python -m unittest discover -s tests -p test_pit_pavement.py`. The two rules are isolated to the F1 25 pit surface in adapter 0.14.0. Mesh connectivity adds a sort and one sparse graph per input. The banking check traces additional rays only for a failing height span with passing adjacent steps.

Use the prior preview for comparison and rollback. Review against new packages and live evidence before stable promotion. Aggregate improvements do not label individual stations or prove safety.
