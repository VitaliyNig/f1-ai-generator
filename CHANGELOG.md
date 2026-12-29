# Changelog

## 0.1.0-beta.1 · Separate Windows packages

- Keep the complete offline application local. The F1 25 adapter, native output, solver, clearance model and existing formats remain at the alpha.26 baseline.
- Share the synthetic reference car with a separate Creator package for analysing a supplied CSV line. Core 0.4.0, adapter 0.14.0, API 1. See [distribution scope](docs/DISTRIBUTION.md).

## 0.1.0-alpha.26 · Pit surface calibration

- Recognize connected paved surfaces under tyres and check raised obstacles relative to the measured road slope in F1 25. Preserve source material identities, steering limits, pose coverage and the 30 cm reserve.
- Distinguish continuous banking from a step using independent floor samples. Report where the calculation used connected pavement or banking. Adapter 0.14.0, core 0.4.0, API 1. See [Pit clearance](docs/PIT_CLEARANCE.md).

## 0.1.0-alpha.25 · Pit section explanations

- Show the centred causes separately when a clearance margin triggers the first obstacle check. Keep overlapping counts visible and distinguish projected tyre support from body clearance.

## 0.1.0-alpha.24 · Pit clearance findings

- Separate on-line findings, clearance reserve and drift or yaw. Report the model steering minimum and planning margin separately.
- A completed pit inspection lists warnings or information. An actual export refusal is still critical. The full strict test, CLI verdicts, repair constraints and exit codes are unchanged.
- Distinguish the full tyre projection from its centre sample. Mark on-line and margin-only samples separately and split affected areas at clean gaps. F1 25 adapter 0.13.0.

## 0.1.0-alpha.23 · Creator run log

- Open **Run log** with Ctrl+L in either desktop view to follow the current stage and review up to 12 runs this session.
- Show critical errors, warnings, actions, pit locations and the affected vehicle. Keep cancellations distinct from failures and flag uncertain ZIP publication.
- Save private text with **Save text log** or `--log`. Include the structured `run_log` in CLI results and use only approved identifiers from it in the diagnostic ZIP.

## 0.1.0-alpha.22 · English by default

- Start in English regardless of the operating system language. Keep an existing preference for English or Russian across updates.
- Check the first screen and both language switches in the bundled desktop test. Calculation and export behavior are unchanged.

## 0.1.0-alpha.21 · Interactive result review

- Open the saved or blocked result in a dedicated view. Inspect pit sections by distance from entry. Review clearance and steering independently.
- Pick a gear prompt to see its start and associated braking markers. Keep result review separate from a new calculation. Improve Russian and English labels.
- Exercise both views and languages in the bundled desktop check. The F1 25 adapter, native output and solver remain at their alpha 20 revisions. Offline preview only.

## 0.1.0-alpha.20 · Pit correction and driver aids

- Fit eligible pit gates before fleet calculations. Verify affected cubics on the saved geometry and report any inherited conflict by location. Keep original controls with `--keep-pit-line`.
- Generate corner-only DRL intervals and suggested-gear windows from final markers, racing waypoints and dry VP data. Preserve existing pit DRL and unambiguous forced gear settings. Retain the authored hints with `--keep-guidance`.
- Put missing pit yield intervals inside the native markup list. Recover earlier misplaced preview entries when their schema matches exactly.
- Add settings, Russian and English tools, chart labels, driver aid overlays and direct navigation from the result to the affected pit sections. F1 25 adapter 0.12.0, core 0.4.0, API 1. This offline preview has no in-game verification.

## 0.1.0-alpha.19 · Pit approach verification

- Preserve a confirmed pit entry braking zone when the selected main line changes the approach speed. Keep both sets of measured evidence and calculate every published profile on the applied line. F1 25 adapter 0.11.1.
- Show the reason for the added marker, remaining corner warnings and donor race length concerns in the desktop report. Require verified archive readback before displaying a saved result.

## 0.1.0-alpha.18 · Calculate and apply all

- Discover compatible Steam installations automatically. Open a Swofty archive by choosing it or dropping it on the new home screen. English and Russian are available for this workflow.
- Optimize the measured trajectory and apply only checked native gate changes. Rebuild the full AI in the same transaction, verify a separate ZIP and retain the original. The corresponding command is `f1-ai apply track.zip`.
- Report actual gate changes, new main VP sampling, inherited whole-lap findings, the separate pit clearance verdict and warnings. Review the result with per-car charts. The previous diagnostics and existing-line export remain available under Advanced tools.
- F1 25 adapter 0.11.0, core 0.4.0, API 1. This experimental workflow needs a full local CasADi/IPOPT installation. No in-game testing or certification.

## 0.1.0-alpha.17 · Pit limiter compatibility

- Restore connector calculations for older layouts with only a named pit limiter. If the marker is missing the braking margin stays unknown.
- Reject conflicting named and typed intervals before speed calculations. Export still requires the explicit native type, even with repairs enabled. The F1 25 adapter is 0.10.1.

## 0.1.0-alpha.16 · Pit clearance

- Measure static physical and volume constraints from a local Swofty track, native collision data and all handling profiles named by the pit clocks.
- Compare changed junctions, show failed stations on the map and report the physical verdict separately from ZIP integrity.
- Add an optional strict export gate and check the bundled ray tracer on Windows. The game adapter is 0.10.0. API 1 and core 0.4.0 are unchanged.

## 0.1.0-alpha.15 · Windows package verification

- Isolate the freezer search path, validate installed metadata and native file origins, and include a Windows runtime inventory in local builds.

## 0.1.0-alpha.14 · Windows compatibility

- Preload the IPOPT library by its full Unicode path in the Windows CasADi 3.8.2 runtime. Check the actual solver plugin when detecting availability.

## 0.1.0-alpha.13 · Local preview

- Route standalone work through a registered game adapter. Advertise the project format and installation prerequisites. Reject incompatible schema values on import and export.
- Add normalized speed grid, vehicle and energy contracts to core 0.4.0 with explicit checks of units, shapes and power coverage. Keep the existing physics laws and API v1.
- Include the offline guides, research protocols and portable file verifier in the Windows folder. See the [distribution review](docs/DISTRIBUTION.md) for limitations.

## 0.1.0-alpha.12 · Installed data

- Add a read-only comparison across the installed layouts, paired dry and wet clocks, braking episodes, strategies, surface coverage and held-out circuit families. Preserve failed and incomplete comparisons.
- Add interactive reference plots and a separate hosted comparison runner for 69 synthetic numerical cases.

## 0.1.0-alpha.9 to alpha.11 · Measurements and experiments

- Compare recorded AI laps, independent validation sessions and matched qualifying evidence. Preserve unknown packet fields.
- Add versioned lateral force laws, three registered comparison protocols and analytical controls. Experimental laws remain opt-in for synthetic and profile analysis. The deployed VP model stays unchanged.

## 0.1.0-alpha.7 to alpha.8 · Line analysis and desktop

- Add measured 3D trajectory optimization, fallback and optional CasADi with IPOPT. Verify candidate gate transfer in memory.
- Add interactive route, braking, speed and strategy review, cancellation, progress messages, redacted support reports, build identity and local runtime checks.

## 0.1.0-alpha.2 to alpha.6 · Native synthesis and export

- Generate brake settings, main and pit VP clocks, fuel, tyres and energy per vehicle using local resources.
- Add measured road and pit constraints, full roster selection, guarded repair options and validated export to a separate file. Preserve unrelated track resources.

## 0.1.0-alpha.1 · Private preview

- Extracted periodic numerical methods, a three-dimensional QSS solver and the initial F1 25 handling adapter.
- Added read-only Swofty inspection, local profiles, pit sensitivity, energy analysis and a preliminary viewer.
- Added synthetic checks, a CSV comparator and a diagnostic archive. Native resource export remains disabled.
