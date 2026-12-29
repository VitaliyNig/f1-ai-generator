# Offline telemetry

Use local recordings that you are allowed to process. The program opens no socket, starts no game, uploads nothing and never tunes a model or writes game resources from a capture. Keep full JSON private. It can contain vehicle and session identifiers, measured traces, hashes and setup comparisons. The optional diagnostic ZIP contains only allowlisted technical fields.

## One aligned lap

```powershell
f1-ai telemetry lap.csv profiles.json --car f1_2026_vehicle_package/ferrari --out errors.json
```

Choose the exact vehicle key from a saved `profiles` report. The CSV needs unique `distance_m,speed_mps` columns, a common start line, increasing stations in [0, length] and nonnegative speeds. The finish uses the first speed. Compare the interpolated model to every sample with equal weight. The sign is **model minus measurement**. A graph may show up to 10,000 points. All samples enter the mean absolute error, root mean square error, bias and peak absolute error. Check origin, track, driver, handling, setup, tyres, fuel, weather and mode independently. Import is limited to 16 MiB and 500,000 samples.

## Recorded AI laps and independent validation

```powershell
f1-ai telemetry training.csv profiles.json --format ai --car f1_2026_vehicle_package/ferrari --validation holdout.csv --calibrate --out validation.json
```

Use `--additional` for another training file. Repeat `--validation` for additional held-out files. The desktop supports one of each. Use UTF-8 CSV and these fields.

| Field | Convention |
| --- | --- |
| role, quality | Only `ai` and `candidate_for_review` enter the calculation. These are capture labels, not proof of clean driving. |
| formula | 0 for F1 2025, 13 for F1 2026 and 2 for F2. The formula does not distinguish F2 seasons. |
| track_length_m, distance_m, speed_kmh | One length within 2% of the reference. Only in-lap points enter the bins. |
| session_uid, car_index, epoch, lap | One session per file. Use a nonzero, unsigned 64-bit session ID for multiple files. Use the physical car slot. Legacy records without a slot need a participant identifier. |

At least 300 observations and 95% distance span are required per retained lap. Each file must cover at least 95% of the five-metre bins before and after registration by lap fraction. Each lap contributes its median residual once per occupied bin. Take the median across laps in that bin, then weight occupied bins equally. An unobserved bin has no score. The sign here is **recorded AI minus model**. Raw traces and group summaries use km/h. The aggregate errors and fitted offset use m/s. A cohort comparison against one VTF profile cannot establish which car, controller or setup produced a difference.

The optional constant offset minimizes absolute error on training bins only. For training residuals r, fit b = median(r). Evaluate the independent residuals e and e − b, retaining both scores even if the second is worse. If any reference speed plus b would be negative, the fit is infeasible and no adjusted score is reported. Calibration is diagnostic only. No spatial shift, scaling, repeated fitting, decision threshold or model promotion occurs. A different session does not ensure a different circuit. Reserve unseen circuits separately. Both speed comparisons remain Inconclusive.

Duplicate content, repeated laps, mixed formulas, reused validation sessions, flat observations and changed inputs fail closed. At most 32 files are accepted with 256 MiB and two million rows per file. The dense comparison is limited to eight million lap-bin pairs per group. Avoid small timing differences as evidence when the alignment and recording uncertainty are unknown.

## Paired qualifying comparison

```powershell
f1-ai qualifying --track circuit --length-m 5000 --class f1_2026 --baseline-run first.bin.gz a1.json --candidate-run second.bin.gz b.json --baseline-run third.bin.gz a2.json --out pace.json --human
```

Supply one to eight runs on each side. An archive can appear more than once for distinct sessions. Use a context JSON object per run, with these fields from the actual capture and deployment records.

| Field | Source |
| --- | --- |
| session_uid | Nonzero decimal string identifying the recorded session |
| track_code, track_id, package | Native code, recorded numeric ID and category with the suffix `_vehicle_package` |
| capture_sha256 | Lowercase SHA-256 of the entire compressed archive or JSONL |
| baseline_zip_sha256, baseline_erp_sha256, line_sha256 | SHA-256 of the package, resource archive and line used for that run, including candidate runs |
| exe_sha256 | Recommended SHA-256 of the executable for every run. Matching UDP version fields alone do not authenticate the game build. |

Use `--predicted-gain` only for an independently frozen prediction. The finish normally uses the lap transition with motion checks. `--finish-plane` takes a JSON object with the left and right XYZ points and a forward XZ normal in the same frame. `--segments` may reference a matching `race-ai-corner-pace/1` receipt. The optional segment comparison preserves the selected laps and checks the line binding. Missing evidence is reported separately.

- The offline reader covers selected version 1 records in the [EA F1 25 telemetry format](https://forums.ea.com/t5/s/tghpe58374/attachments/tghpe58374/f1-games-game-info-hub-en/61/5/F1%2025%20Telemetry%20Output%20Structures.txt) and the [EA 2026 Season Pack format](https://forums.ea.com/t5/s/tghpe58374/attachments/tghpe58374/f1-games-game-info-hub-en/61/8/2026%20Season%20Pack%20Telemetry%20Output%20Structures%20%281%29.txt). It uses the two packed layouts with 22 and 24 slots. The year of the packet format does not identify a vehicle class. Names are skipped.
- Gzip payloads begin with `F1QUDP01`. Each little-endian frame contains elapsed seconds as binary64, a port and a byte count as unsigned 16-bit integers, then one datagram. Alternatively use `ai-udp-capture/1` JSONL with a recognized layout hash in the meta record and base64 datagrams in the packet records. An explicit capture and context pair is required at the CLI. Metadata cannot redirect it to another recording.
- At most 1 GiB of decoded datagrams, 1,500,000 packets, 16 selected sessions per archive, 8 KiB per packet, 8 MiB per metadata object and 65,536 characters per JSONL line are admitted. Store data on a trusted local volume. Verify checksums separately before processing.
- Require distinct sessions and consistent version declarations per side. The two sides need different archives and lines for a claim. Check final classification and lap history, timing, identity, motion, flag state, setup, compound, tyre age, track, formula, offline qualifying and dry conditions. Select the best qualified lap of each AI driver in each run once. Pair only drivers present in every run with matched conditions and a starting fuel range up to 0.5 kg. Repeat the analysis on that subset within 0.1 kg. These limits screen comparability and do not correct for mass.
- For each paired driver, subtract mean candidate time from mean baseline time. Report the median of those gains. Repeat spread is the median across paired drivers of the larger within-side time range. At least three pairs are needed. Without repeated baseline observations the result is inconclusive. Require an absolute gain above both repeat spread and 1 ms, and a two-sided sign test at 0.05 divided by the comparison count. Ties count against the directional claim. Drivers in one session share conditions. This consistency check does not establish independent replication.
- The report also shows clear laps, rejected observations and descriptive contact counts with incomplete sessions. Contact events require compatible nearby motion records. They cannot establish fault. A measured gain is Review, a loss or insufficient data is Failed and limited evidence is Inconclusive. UDP cannot prove what was installed. Even Review requires independent confirmation and evaluation of safety regressions.

See [the benchmark protocol](../BENCHMARKS.md) for what these results can support. Never publish raw captures, context files or proprietary inputs in an issue.
