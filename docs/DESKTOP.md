# Desktop guide

Open the local Windows preview by starting `f1-ai.exe` without arguments. Keep its accompanying files together. For a Python installation, use `f1-ai-gui`, `f1-ai gui` or `python -m f1_ai.gui` in an environment with Tk. See the [installation and distribution notes](DISTRIBUTION.md) before sharing any build.

The first launch uses English on every system. Select **RU** for Russian or **EN** to return to English. Your choice applies to the home screen, reports and the next tools window. The app saves only the language code in your configuration folder and keeps your choice across updates. If it cannot read a valid preference, it opens in English. Raw JSON, game identifiers and file paths keep their original spelling.

## First run

1. Drop a single Swofty track ZIP onto the window or the Windows executable, or select **Choose ZIP**. Ctrl+O opens a file. Ctrl+V accepts a copied path. You can also use `f1-ai gui track.zip`. Opening a package validates it and displays the map. This does not start a full rebuild.
2. Check **Game**. A single compatible F1 25 installation is selected automatically. For multiple results choose one from the menu. If none are available, browse to the folder containing `F1_25.exe` or retry discovery. No file is started. Only Steam 1.27 with the required data is supported.
3. Review **New ZIP**. The first unused `_AI.zip` name is suggested. **Change** lets you choose a new file elsewhere. Select **Calculate and apply all** or press Ctrl+Enter. Allow several minutes. Escape or **Cancel** requests a stop at the next safe point. The final publication step is protected from interruption.
4. Use **Show ZIP in folder** to locate the copy and **View report** to review changes and warnings. Ctrl+S writes the private JSON. The new ZIP is kept separate from the input. It is never installed. If a check blocks the operation, open **Details** for the reason. Use **Start over** for a different track.

The [guided command](APPLY.md) uses CasADi/IPOPT and a complete fleet. It automatically permits the bounded connector, marker and controller corrections described there. The result screen distinguishes ZIP verification, model estimates, original track findings and the physical pit clearance verdict. Review warnings before using a copy. [Краткая инструкция на русском](START_RU.md).

Before starting, **Settings** lets you disable pit-line fitting or [driver aid updates](DRIVER_AIDS.md), and optionally require full physical clearance before saving. These options apply to the guided calculation. Review a remaining pit warning with **Show on map**. It centres an on-line issue first when available. Red marks on-line findings. Amber marks clearance margins or drift only. **Next issue** cycles through the remaining locations and the tightest turn if needed. Read the approximate distance from pit entry and the reason below the map.

## Advanced tools

Choose **Advanced tools** or press F1 to see individual operations in the selected language. The verified game and selected package are carried over. After a successful guided rebuild you can also open the resulting map and per-car graphs there. Close the tools window to return to the home screen.

1. Select **Run benchmark** to check the numerical routines with no game or track. Read the separate physical assessment in **Checks**. A reproducible result can still have an unresolved model discrepancy.
2. Select **Open track** or press Ctrl+O to inspect a local Swofty ZIP. The inventory and main route are read without launching a game. **Validate** runs the additional layout checks. Missing data can prevent advanced operations.
3. Choose the supported adapter at the top and use **Detect game** to select the installation directory. The header shows the verified version and capability count. The check list gives the capabilities and detected classes. An unknown installation cannot supply the physical model.
4. Choose a calculation. **Speed profiles** is a useful first pass. Select one or more classes and optionally enter a native team ID. Leaving that field blank evaluates all matching teams. The active vehicle selector appears with the results.
5. Press Ctrl+Enter to run. The job starts the same CLI used for automation. Long jobs show current stage and vehicle counts. Escape or **Cancel** requests a stop at the next safe checkpoint. Closing the window during a calculation waits for that checkpoint. Wait for the process to finish before moving files.

## Run log

Select **Run log** or press Ctrl+L on the home screen or in Advanced tools. The menu shows up to 12 recent runs, including validation and cancelled runs. Select an earlier run to compare results. The header shows the current or last stage and the elapsed time at the last update. A calculation can stay on one stage until the solver reaches its next checkpoint.

| Filter | How to use it |
| --- | --- |
| Critical | Read the failed stage, reason and next step. A rejected calculation stops before export. A later report or disk error may leave a ZIP, so check the output status before retrying. |
| Warnings | Review a finding that did not itself stop the job. Inspect any listed pit distances on the track. Strict clearance makes unresolved pit findings block export. |
| Information | Follow the stage history, vehicle passes and cancellation notices. Times are offsets from the start. |

A completed **Pit clearance** inspection can return a warning about the line or an informational **PIT_MARGIN** when only a planning margin falls short. For example, **PIT_BLOCKED** means strict clearance stopped the save. Read **PIT_CLEARANCE** for affected distances and causes, correct the source and rerun. The **All** view lists critical errors first. A successful offline check does not establish in-game behavior.

History is cleared when you exit. **Save text log** saves the entire selected run, including technical details that may name private paths. **Save JSON** on a result saves the full local report. **Diagnostic ZIP** contains a restricted summary with stage and issue codes. Inspect both entries before sharing. The app sends nothing automatically.

## Calculations

| Operation | Inputs and scope |
| --- | --- |
| Speed profiles | Set fuel, grip, wing and qualifying energy. The optional pit sensitivity study requires all three speeds in m/s. Main braking bands show modeled deceleration. |
| Braking and VP | Use measured mode for a real collision surface, controllers, aero zones and per-class pit limits. Fixed geometry needs an explicit pit limit and is for comparisons. |
| Race strategy | Use measured clocks to calculate fuel, tyre and energy tables. Verify curve units and row choices. Full roster includes auxiliary classes and safety vehicles where supported. |
| Corridor line | Fits an experimental minimum-curvature trajectory without game data. |
| Racing line | Select auto, CasADi with IPOPT or the fallback. Inspect the continuous solution, optional transfer into native gates, lap estimates, convergence, checks and unsupported contacts. No candidate can overwrite a package. |
| Telemetry | Select a saved profile, a vehicle and the [CSV format](TELEMETRY.md). Use aligned for one SI lap or ai for a recorded cohort in km/h. Optionally add an independent session and test a constant offset. Inspect both graphs and the validation changes under Checks. Paired qualifying replay uses the CLI. |
| Installed references | Select one layout, eight common layouts or the full panel, then review [coverage, paired errors and force-law effects](INSTALLED_REFERENCES.md). The optional partial panel cannot certify surface contact. |
| Physics lab | Choose a lateral force law and a repeat count. Review the [numerical and physical checks](PHYSICS_LAB.md) independently. |
| Compare versions | Select two compatible benchmark or physics experiment JSON files. Differences are shown per case. |
| [Pit clearance](PIT_CLEARANCE.md) | Preview connector repair and optional line fitting without writing a package. Look for red and amber samples on Track and inspect the physical limits in Checks. |
| Package export | The default performs an in-memory dry run. The package source, controller binding and repair switches determine which changes are permitted. Review [the export contract](EXPORT.md) before enabling writes. |

After **Detect game**, the desktop checks the available operations against that installation. Changing the directory clears the stored build. Run detection again after a game update. Each calculation checks the installed data independently.

The full roster, team and class filters apply to fragment generation and strategy. Package export independently requires the complete supported roster, using the configured track setup. A faster experimental line, different wing or partial result in another tab cannot leak into an export.

## Reading and saving a result

- **Track** overlays the input and candidate or displays the main and pit routes. Use the mouse wheel to zoom, drag to pan and double-click to fit. Hover over orange markers for gate IDs. An off-route pit reference has no invented main station.
- **Graphs** lets you select a signal for the chosen vehicle. Hover to inspect samples. The main and pit comparisons use the same physical row from the original and generated files. The [report guide](USAGE.md) explains how the row is selected. Braking ticks and shaded deceleration bands have different meanings. A brake-only vehicle has no VP graph.
- **Checks** lists explicit failures, warnings, solver outcomes and available game capabilities. Select a row to read its full message. The status of a trajectory is independent of convergence.
- **Details** shows a bounded summary. **Save JSON** or Ctrl+S writes the complete local result, which may contain private track data. **Diagnostic ZIP** creates a compact archive for manual review. There is no automatic upload.
- When a different operation is selected, the existing result stays visible until the next calculation completes. Its header identifies the original operation and track. Cancelling leaves the last completed result available.

To obtain native fragments enable **Save native fragments** and name a new directory. For a standalone package select **Write a new ZIP** and choose a new file outside the installation. In this advanced operation all repair options start disabled. A large dry run can require several GiB of available memory. Verification of a new ZIP does not certify race behavior. Keep the original and all locally sourced data private.
