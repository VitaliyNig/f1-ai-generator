# Exporting a Swofty track

Use an authorized local F1 25 track and the supported game build. The exporter works offline and never installs a mod or launches the game. Keep exports private. They may contain game resources, original third-party code and data from your installation. Inspect existing native extensions before use.

Use [apply](APPLY.md) to optimize and apply the racing line before the full rebuild. This page describes `export`, which keeps the input main racing line and accepts individual repair flags.

## First run

```powershell
$game = "C:\Games\F1 25"
$track = ".\track.zip"
f1-ai detect $game
f1-ai validate $track --human
f1-ai export $track --game $game --verify-only --human --out review.json
f1-ai export $track --game $game --destination .\reviewed-track.zip --human --out export.json
```

Choose new names in existing folders. Read the report before using the package. `validate` checks a subset of the input. `export` also calculates every car, serializes the whole candidate and reads it back. The in-memory option discards the candidate and has a 2 GiB limit for both the original and the generated ZIP. Allow additional memory for the solver. Use a new destination file to stream a larger archive. A failed calculation never replaces a prior result.

### Required inputs

The current adapter accepts Swofty schema 1 with one declared ERP, one root track addition, optional localized names and ordered database documents. It needs one active main route and an open pit route, TrackSpace and markup, supported TRN collision, an unambiguous length, an accessible track database and matching handling assets. Five native controllers are checked per car. All racing classes require complete dry and wet brakes and both VP blocks. The source supplies each native row roster, geometry and template metadata. Incomplete racing rosters, unsupported roles, ambiguous settings, unknown builds and missing physical data fail the full operation. For partial work, use `inspect`, `profiles` or the individual team commands in [Usage](USAGE.md).

A connector probe can measure an older layout that identifies the limiter by name alone. Speed calculations require one `pit_limiter_on` on `pit_1`. If a typed marker is present it must identify that same interval. Export also requires exactly one explicit `pit_lim_on` attribute. Missing or contradictory limiter data cannot be repaired with `--repair-pit`.

The solver uses the package wing and pressure. The `--wing auto` research mode is available in measured analysis. It does not silently change a published setup. The pit clock follows `pit_1` at 5 m spacing. Speed caps apply to all serialized intervals touching the limiter. Special classes without a proven database mapping keep their incoming cap. Safety cars receive approximate brake tables and no VP or race strategy.

### Physical review

A verified archive can inherit a pit clearance problem. Check the separate `pit_clearance.status` in the report. Add `--require-pit-clearance` to block output on any rejection or missing clearance evidence. The [pit audit guide](PIT_CLEARANCE.md) explains the static checks, required inputs and changed junctions.

### Explicit repair options

Use only the options justified by the input report. Pass the same options to verification and export.

| Option | Permitted change | Required check |
| --- | --- | --- |
| `--repair-pit` | Reconnect an invalid pit junction to an existing gate and supply a missing `pit_ai_yield` interval | Forward links, braking margin before the limiter, mandatory markup, passing transitions and channel budgets |
| `--repair-zones` | Shift adjacent main corner boundaries by up to two gates per correction or add a measured pit entry brake below ID 910 and its missing corner | Preserve existing brake IDs and ownership, compile markers again, repeat the fleet calculation and require identical VP clocks and complete coverage |
| `--align-controllers` | Select the same car and configured wing from a supported track in the installed game | Validate all five controller families, verify every solver input and reject a partial match |

These corrections leave gate coordinates, track widths, white lines and service boxes in place. A failed proposal blocks export. Review every item in `layout.changes`. Offline geometry checks do not certify every contact, garage interaction or runtime behavior.

### Reading the evidence

- `vehicles` lists source and output hashes, per-car conditions, physical state counts, lap and pit times, strategy curves and speed checks. The approximation warnings apply to the selected calculation only.
- `corner_coverage` reports dry and wet row counts, speed minima and apexes in the correct station domains. `layout` reports junctions and channel counts.
- `fuel_plan` is the proposed complete database plan. Export owns only fuel and lap fields plus the corresponding record shape. Existing weather, calendars, grid and garage settings keep their owners. A missing ERS configuration is derived from a preliminary VP result and local reference tracks. Review that estimate in the game.
- `race_distance` compares each race slot with its donor. A missing donor distance or a difference above 15% triggers a review. This threshold is a diagnostic convention. The solver calculates per-team tyre tables and preserves the original global wear and pit spline calibration.
- `export` records the changed resource families, controller counts, metadata documents, checked fragments, original integrity, preview mode and candidate SHA-256. A successful export means the offline checks passed. The report states `runtime_verified=false`.
- Treat full reports as private. Share only a manually inspected diagnostic archive.

## File integrity

The ZIP writer creates a separate temporary file beside the requested destination. CRC checks, member identity, decoded document equality, byte-level ERP verification and the source SHA-256 must agree before the final exclusive publication. A conflicting destination or modified input aborts the operation. Preserved ZIP members keep their uncompressed content. ZIP compression and container metadata may differ.

For ERP v3 the writer accepts contiguous local fragments with matching resource names and types. It reconstructs the index from the original, updates the permitted uncompressed and compressed sizes, payload offsets and format checksums, and copies unrelated packed streams unchanged. Verification reads the two inventories in lockstep. Every edited fragment is decoded and compared with the checked replacement. Reversing the allowed index changes must restore every original index byte. Unsupported storage layouts fail closed. No checksums here prove source authenticity.

Both the input and the result must use stored (0x91) or Zstandard (0x11) fragments. A stored payload can itself start with a compression signature. The reader honours its storage flag. The writer also checks the supported AI and graphics resource versions, buffer flags and the per-resource sum of uncompressed `temp`, `tmp0` and `tmp1` sections. The offline budget is 200 MiB to leave margin in the 250 MiB pool. A nonstandard CrowdPlacement version generates a separate warning. Preserving that resource byte for byte does not establish that it loads correctly in the game.

## Python API

```python
from f1_ai.swofty_export import export

def progress(done, total, label):
    print(done, total, label)

preview = export(track_zip, game_directory, None, progress=progress)
assert preview["export"]["verification_only"]
result = export(track_zip, game_directory, new_zip, progress=progress)
assert result["export"]["sha256"] == preview["export"]["sha256"]
```

The two hashes can be compared when the input files, options and codec environment are identical. Use the command-line report for the generator version, revision and complete timing envelope.
