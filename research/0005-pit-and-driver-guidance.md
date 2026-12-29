# RFC 0005 - Pit geometry and driver guidance on the verified line

## Questions and scope

Can a local correction remove a measured pit defect while preserving passing samples? Can the final corner layout also drive the corner-only racing line display and gear prompts? Keep the two decisions separate in the guided offline workflow. Neither changes the speed model, global controller, game files, input ZIP or conditions for the strict pit verdict.

## Decision criteria before integration

- Use the F1 25 Steam 1.27 adapter and the same measured TRN, TS, local wheel profiles, class limits and native cubic. Retain all nine combinations of lateral displacement and heading, paved tyre support, tracking reserve, body and continuous minimum-radius tests. Do not mask end cubics, relax limits, move walls, edit garage positions, change vehicle steering or move the pit clock.
- Prefer the minimum local change inside authored track limits. Lock shared controls, preserve topology, limiter and physical boundaries. Verify height and normal against the road when a gate moves. A change to a control has a four-segment footprint. Measure that footprint again on the serialized proposal, using at least the original sampling density. Reject a proposal if the changed region cannot be independently checked. Recheck all controls on the final axis. Report remaining defects even after a local success. An inability to find a correction is a bounded search result.
- Keep the measured OCP proof for the main route separate from the pit correction. Confirm both from the final data. Preserve brake and VP validation, both marker families, unrelated markup and resources. Preserve the previous calculation mode for comparison. Rollback is by discarding the new copy.
- Derive corner guidance from the final main route, accepted timing and native corner markers. Translate physical positions to native knot coordinates on each TrackSpace spline. Test the start seam, close bends, long straights, missing or ambiguous bindings and edited markup. Explicitly distinguish automatic gear selection from a forced gear. Prefer native dynamic selection where there is no supported override.
- Check candidate markup by binary round trip. Record before and after counts and causes, limits and immutable source digests locally. No private resources or track-specific dispatch. The ordinary package guards and physical clearance are separate outcomes. No claim about the visible HUD or in-game collision behavior.
- Use three known integration packages for regression. All three are development data. Use synthetic geometry, local installed layouts and unmodified profiles to challenge the implementation. Keep the previous 99-pair byte check and complete measured strategy regression. Independent review, other packages and driving evidence are still required.

## Implementation in alpha 20

The guided action fits bounded native pit gates before fleet synthesis. Admission requires a fresh [physical check](../docs/PIT_CLEARANCE.md) with the original limits. In three local integration cases the in-memory workflow removed all flagged stations in one case. A second retained a missing tyre surface and an exit barrier. A third retained an overly tight bend and centre-volume failures even after a separate steering correction. A residual warning is an explicit result. The strict mode still blocks publication.

[Driver aids](../docs/DRIVER_AIDS.md) use the final marker order and per-car dry VP medians. The local markup survey found empty gear values in 248 of 252 hints on 28 layouts. All four explicit overrides used second or third gear. Preserving an override requires a unique match. Bind its original brake before considering nearby derived troughs. Earlier tests showed that a neighbouring trough alone can select the wrong turn.

A separate check found all 31 yield markers inside the native list in these 28 layouts. Write this interval in the same list. Keep the existing 60 m each-side repair policy in physical distance and translate to the closed knot axis. This placement replaces an earlier top-level entry whose visibility was unproven. The game has not been run. Verify stage-by-stage with synthetic fixtures, private integration data and the independent historical reader before any distribution.
