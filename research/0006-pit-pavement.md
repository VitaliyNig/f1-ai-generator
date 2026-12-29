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
