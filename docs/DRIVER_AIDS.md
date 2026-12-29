# Driver aids in the guided calculation

**Calculate and apply all** updates the corner display intervals for the dynamic racing line (DRL) and the turn prompts (`suggested_gear`). Both refer to the final main route. After saving, open **Advanced tools → Calculation result** and select **DRL and gears**. Pick a prompt to frame its start and the corresponding brake markers. The list shows the start distance and the estimated speed in the turn. Auto means the game chooses the gear. To hide this layer, clear **DRL and gears** under the map. Yellow marks the selected corners. A triangle marks the start of each gear prompt. Hover to inspect its distance, gear selection and radius modifier. **Checks** lists the supporting turns. To revisit a pit warning, choose **Pit lane** and select its distance from entry. Browsing the result cannot start another calculation. Use the operation menu for a new job or to return to this map.

Choose **Settings → Update the racing aid and gear hints** to turn this off. The command-line equivalent is `f1-ai apply track.zip --keep-guidance`. Existing-line `export` also leaves these elements alone.

## What is written

- The adapter updates only the dedicated main `drl` and `suggested_gear` attributes in the TM resource's `MarkupList`. A separate missing pit yield interval is handled by the connector repair. Existing pit DRL is retained. When missing, its interval runs between the first and last exclusive mapped pit controls on `pit_1`.
- The corner display follows the existing dynamic racing line layer. The new intervals are intended for the corners-only display setting. The generator does not install a layer, set a player's assists or choose an in-game camera. A missing World reference or DRL instance is reported.
- An empty `gear` leaves selection to the game. A forced `2` or `3` and its modifier are preserved when the source interval identifies one new turn. An ambiguous match, unexpected metadata, conflicting names or missing native evidence stops the update. Inspect the input or use `--keep-guidance`.

## How the intervals are selected

1. Use the final native corner START and END event order and final main brake IDs under 900. For each car, take the median dry speed at every serialized 5 m VP interval. Take a median across cars so each has one vote. The VP grid must match the final gate centres exactly.
2. Find a speed trough near the turn's brake references. Compare each car's approach over up to 250 m with its own trough speed. The median drop determines an authoring modifier of 0.9 at 95 km/h or more, 0.95 at 45 km/h or more and 1.0 otherwise. These are tuning choices. Their HUD effect is unverified.
3. Project racing waypoints in 3D onto one ordered lap of `maintrack`, including the closing chord. Transfer timing positions through the corresponding centre and racing stations. Encode intervals by interpolating between TrackSpace knot indices. Keep distance, VP indices and knot fractions distinct.
4. Begin the display at least 95 m before each turn and extend it for earlier braking. End 25 m after the turn. Merge nearby intervals up to 40 m apart when this preserves corner-only coverage. Split a display at the lap seam. Each turn with a main brake gets a prompt. Trim nearby prompts without losing the brake references or trough.
5. Read the resulting binary markup back. Check interval order, disjoint prompts, coverage of every referenced brake and trough, the pit marker and unrelated fields. Re-read all serialized fragments before publication.

See `guidance.before`, `after`, `layer`, `gears`, `evidence` and `archive_readback` in the [guided report](APPLY.md). In verification mode `applied` is false. The graph shows an offline projection. Actual timing, selected gears, colours and display in the game still need a driving test.
