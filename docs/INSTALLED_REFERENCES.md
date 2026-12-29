# Installed reference guide

Use this offline experiment to compare a reconstruction with the tables already in a licensed F1 25 installation. No track ZIP or game process is required. The experiment writes a local report only. Use a fresh output name.

```powershell
$game = "C:\Games\F1 25"
f1-ai detect $game
f1-ai native-reference --game $game --track monza --out monza.json --human
f1-ai native-reference --game $game --track monaco --track suzuka --plot-data --out pair.json --human
f1-ai native-reference --game $game --out eight.json --human
f1-ai native-reference --game $game --all-tracks --all-teams --include-partial --progress --out all.json --human
```

In a standalone Windows folder replace `f1-ai` with `.\f1-ai.exe`. The desktop provides the same selection in **Installed references**. Choose an individual circuit first. The default CLI panel has eight layouts and five vehicles each. The largest panel has 28 layouts and 22 vehicles each, including 2025 and 2026 race constructors and the 2025 F2 car. Allow tens of minutes for a large panel. Cancellation is checked between vehicles. Nothing is installed.

## Reading the report

- Check `planned`, `checks`, `circuits` and per-vehicle `reasons` first. The command keeps a failed comparison report and exits 1. Exit 2 indicates a command or runtime error. A complete structural pass leaves playing quality and model promotion unresolved.
- `measured`, `partial` and `rejected` are separate summaries of the selected dry and wet rows. Summaries give each eligible track and vehicle pair equal weight and identify the worst error. Inspect individual cases before accepting a change. A missing comparison contributes no fabricated number.
- Without `--include-partial`, a track with incomplete classified TRN coverage has no vehicle results beyond **Not Tested**. The optional calculation retains the solver's neutral numerical bank fallback only at the listed missing indices. It cannot certify grip, height, bank or line feasibility.
- The input alignment record preserves both source widths and differences in brake IDs. Some installations have a pit clock shorter than the full open `pit_1` axis. Compare the shared 5 m prefix only. The output check covers all rows and all intervals touching the limiter. An original interval above an assumed cap can reflect different station alignment. It cannot establish an in-game speeding incident.
- A mismatched main width prevents time, handling and strategy comparisons. The diagnostic can reconstruct a new clock on the physical grid using native header identities alone. Mismatched marker rosters and exact repeated terminal wear samples remain input failures. When two identical final wear pairs coincide at progress one, a validated in-memory copy permits separate diagnostics. No correction is exported.
- `clocks` compares all rows by compound at the tabulated 5 m lookup step. `anchors` selects specific matching header rows nearest base mass and measures their speed on the physical route. These two conventions answer different questions. Their errors can differ. The final sampled station can precede the timing seam.
- The dashboard shows **production VP** error against installed data at each anchor. **Speed gap** compares signed residuals. **Law effect** compares each alternative force law to the same flying-lap QSS baseline. The three QSS laws do not reproduce the entire VP controller. Each plotted point averages up to ten consecutive intervals. The numerical scores use every interval. The raw traces are included only with `--plot-data` or in desktop results.
- The command evaluates every QSS law 3 to 20 times and requires identical hashes. The native pipeline runs once per vehicle. `peak_bytes` is the high-water mark for the whole process. `seconds` measures individual QSS solves. Compare timings only with matched hardware and repeated runs.
- `folds` holds out the entire circuit family in both directions. Only a constant offset is fitted on other families. The separate cross-class diagnostic trains on different classes. These inputs already informed some existing models. A favorable fold does not establish independent validation or change a coefficient.

The report schema is `installed-references/1`. See [RFC 0003](../research/0003-installed-references.md) for row selection and frozen decisions and [metric definitions](METRICS.md) for units and uncertainty. Keep the report private. A support ZIP includes counts and build metadata only. Inspect it before sharing.
