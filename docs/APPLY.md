# Optimize and apply a complete package

Use **Calculate and apply all** on the [home screen](DESKTOP.md) or run the same transaction from the command line. It needs a complete local solver, a compatible installation of F1 25 Steam 1.27 and a full single-layout [Swofty package](EXPORT.md). A calculation can take several minutes. The original archive and installation are read-only.

```powershell
f1-ai discover
f1-ai apply .\track.zip
f1-ai apply .\track.zip --game "C:\Games\F1 25" --destination .\my-line.zip --out .\run.json --progress --human
f1-ai apply .\track.zip --verify-only --require-pit-clearance --human
```

- With no game path, discovery reads local Steam libraries and installation records. Only one compatible installation can be selected automatically. Use `--game` to resolve ambiguity. The executable is fingerprinted locally. It is never executed.
- Default output is `track_AI.zip` beside the input. If that name is taken the next name is `track_AI_2.zip`. For protected locations the app can suggest a user directory instead. Explicit targets must be new files outside the installation. Use `--source-sha256` with the validation digest to bind an automated run to the same input shown on screen.
- The defaults enable [pit fitting](PIT_CLEARANCE.md) and [driver aids](DRIVER_AIDS.md). Use `--keep-pit-line` to keep exclusive pit controls while allowing mandatory link repairs. Use `--keep-guidance` to preserve authored DRL and gear hints. Both options can be combined.
- `--verify-only` holds the new archive in memory and discards it. See [export limits](EXPORT.md). `--plot-data` includes local map and clock arrays. `--out` retains the full private report. No files are shared automatically.
- Exit 0 means the offline transaction succeeded. Exit 3 is a rejected result and 2 indicates a calculation, compatibility or input error. Cancellation before publication returns 130. Look at `publication_started` if an error occurred while saving a separate report after the checked ZIP had been published.

## What happens

1. Reopen the package, identify the build and inspect the track, collision data, controller roster, database and native templates. The desktop checks that the ZIP matches the previous preview. The guided action permits the [bounded repairs](EXPORT.md) automatically. Resolve eligible pit junctions and mandatory yield first. Keep repaired fork and join controls fixed.
2. Solve the measured three-class [trajectory](TRAJECTORY.md) with 40 kg and the configured wing and pressure. Require converged CasADi/IPOPT and an accepted native transfer. A diagnostic report cannot authorize an edit. Selected portions of the original line can remain in place. The gate counts and chosen variant are in the report.
3. Re-read the actual BXML and metadata. Recheck continuous forward progress, physical boundaries, gate identity, contact and pace on that serialized curve. For every moved gate require full terrain evidence on all affected four-control segments. Existing issues may remain on identical, untouched controls. Require no lost whole-lap passes, no further degradation beyond the established shape limits, no loss per class and a repeatable overall model gain. See [the decision record](../research/0004-guided-application.md) for negative results.
4. Measure the physical pit route. Where possible, move only eligible pit controls. Verify the complete changed area on a re-read native spline. Rebind the approach comparison and strategy to the accepted geometry, keeping the pit clock axis and limiter fixed. See `pit_correction.baseline`, `proof` and the final `pit_clearance`. A partial correction can still leave warnings on untouched sections.
5. Calculate braking, VP, fuel, tyres, energy and controller data for the eligible roster using the accepted geometry. The main clock follows the new 5 m geometry after the original axis has been validated. Keep the pit block on the separate TrackSpace route at 5 m. Keep every row identity and header. Safety cars receive brake settings only. When necessary a single late main brake may advance by one or two gates within the same corner. A paired main START may advance with a reciprocal update only if its fixed pit counterpart is no farther away. Require consistent channel ownership, improved coverage, a full second calculation after any marker edits and complete final checks.
   A changed main approach can reduce the measured slowdown on a pit entry bend below the braking threshold. On an unmarked bend before 910 the guided run re-evaluates the witness vehicle on the original main line with identical pit inputs. If that car requires a brake at the same original gate and station, the generated annotation covers both approaches. `layout.changes[].approach_evidence` keeps both measured drops, the witness rows and clock hashes. Every final VP row comes from the new geometry. Review any `corner_coverage.findings`.
6. Derive corner-only DRL intervals and gear prompts from final brake markers and dry clocks. Verify the exact TM binary and related metadata. Check `guidance.after` and `guidance.layer`.
7. Check the geometry digest again at the resource boundary. Merge the changes, verify the saved archive, preserved fragments and both inputs, then publish the new file without overwriting a competing writer. A failed transfer cannot silently publish the old line. The separate `export` command still uses the original line.

## Interpret the result

Check `trajectory.applied`, `archive_readback`, `attempts`, `contact.unchanged_findings`, `before.checks`, `after.checks`, `verification` and `laps`. Negative lap changes in seconds are model estimates. `applied` is false for an in-memory run. `export.sha256`, `resource_changes`, `layout.changes`, `corner_coverage` and `warnings` describe the copy.

A verified ZIP can retain inherited whole-lap and **physical pit clearance** findings. Review them before use. For an absolute [pit clearance](PIT_CLEARANCE.md) requirement pass `--require-pit-clearance`. The existing diagnostic review may reject the complete lap while the guided workflow accepts a strictly checked subset of changes. Neither outcome certifies in-game race behavior. No mod is installed. Discarding the new copy leaves the input intact.
