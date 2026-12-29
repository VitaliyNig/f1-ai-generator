# Distribution review

## Beta 1 decision

Keep this repository, its history, the full Windows directory and wheel private. The project owner has no separate confirmation covering transfer of the F1 25 adapter. [EA's content policy](https://help.ea.com/en/articles/security-and-rules/ea-content-policy/) does not establish specific authorization for this use or grant third-party rights. The origin of calibration parameters, build references, reconstructed behaviours and any game-specific data still requires a rights review. This is a conservative packaging decision, not a legal determination about independent software. No rights to game data, logos or other parties' marks are offered. The project is independent and unaffiliated.

Only the original **Racing AI Creator Beta 1** ZIP is intended for external testers. Its allowlist covers a generic speed solver, SI contracts, the existing synthetic benchmark vehicle, a synthetic example, original UI and launcher, version information, MIT text and notices. No adapter, native reader or writer, game models, editor files, history, private inputs or native dependencies travel with it. CSV results are analysis for creators. They cannot be installed in a game. Transfer the unchanged ZIP, never a runtime cache or a track without permission.

Creator uses the system .NET Framework. After consent it fetches unmodified Windows x64 CPython and NumPy archives directly from their publishers, checks each exact size and SHA-256 against its pinned release record, then extracts them for the current user. Their own licenses and bundled notices remain with those files. For an offline installation the user can supply the exact two upstream files locally. The separate dependencies and system components are outside the MIT grant. The remaining component review below applies to the private build.

The project owner selected [MIT](https://opensource.org/license/mit) for original code. Preserve the license and copyright notice in substantial copies, including vendored code. [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) has additional patent and notice provisions. [MPL 2.0](https://www.mozilla.org/en-US/MPL/2.0/FAQ/) would impose file-level sharing obligations. This review does not grant rights to any game or third-party asset.

The preview wheel is pure Python. It does not redistribute Python, Tcl/Tk, native solver DLLs or an ERP executable. NumPy and SciPy are installed separately. For the full set of checks install the wheel with the extras `ocp,pit` for the nonlinear solver and ray tracer. Retain the exact selected wheel notices, including bundled BLAS and compiler runtimes, in any future bundled build. The numerical stack uses [NumPy](https://numpy.org/doc/stable/license.html) and [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) under their respective distribution terms. Optional [CasADi](https://web.casadi.org/docs/) uses the LGPL. Audit the actual [IPOPT](https://github.com/coin-or/Ipopt) binary, linear solvers, plugins and vendor notices before redistributing any of them.

This implementation reads ERP resources directly. The local database reader follows the [Swofty GVDB format documentation](https://launcher.swofty.net/reference/gamedb/format.html). No external engine library, editor tool, extracted XML, track model, game archive, telemetry log or third-party track is in the preview wheel. Public distribution is pending review of the derivation and distribution rights of adapter constants, build references and native behavior descriptions. The MIT grant covers only rights held by contributors. Keep staging private until clearance.

## Independent test protocol

Install the wheel in a clean Python 3.14 environment on Windows. Verify its SHA-256, run the synthetic benchmark, and inspect a locally authorized track. Record OS, CPU, Python versions, game executable identification and adapter capabilities. Run a dry profile, qualifying ERS and the viewer. Test cancellation and unsupported inputs. Keep originals read-only, compare their SHA-256 before and after, and review the diagnostic ZIP manually. Do not send game assets or a full report. Record whether each step passed, failed or was untested. External validation remains open.

## Windows preview

The Windows folder is a local, unsigned PyInstaller build. It works offline with its packaged Python 3.14 runtime, Tcl/Tk, NumPy and SciPy. It never contains an editor, game files, telemetry or example track archives. It targets Windows 10 and later on x64. For measured calculations use a local supported installation and a compatible Swofty ZIP. Keep the whole directory together. Opening `f1-ai.exe` starts the interface. Use the same executable from a terminal for all CLI commands.

```powershell
.\f1-ai\f1-ai.exe --version
.\f1-ai\f1-ai.exe --check-gui
.\f1-ai\f1-ai.exe --check-pit
.\f1-ai\f1-ai.exe games
.\f1-ai\f1-ai.exe benchmark --out synthetic.json --human
.\f1-ai\f1-ai.exe inspect $track
.\f1-ai\f1-ai.exe detect $game
.\f1-ai\f1-ai.exe export $track --game $game --verify-only --out review.json --human
```

The `--check-gui` command exercises the hidden home screen, its two languages, ambiguous detections, output and cancellation states, and a synthetic benchmark in a child copy of the bundled CLI. It needs no game. The build script checks this on a Windows-only executable search path. See the [desktop guide](DESKTOP.md) for user workflows and controls.

The Python wheel in the parent folder supports an independent installation. It contains source modules and the project license. Install it with Python 3.14 using `pip install` and the desired wheel filename. Install the optional `ocp` extra for IPOPT. For offline installation, supply a local wheel directory with compatible dependencies using `--no-index --find-links`. Keep previously tested builds in separate folders or environments. Switch back by selecting an earlier executable or its exact wheel in a separate environment. There is no stable release yet.

## Build and verification

From a clean source revision use a Windows x64 Python 3.14 environment with the runtime requirements, the pit extra (embreex 4.4.0), setuptools, PyInstaller and pefile installed. Use fresh build and output directories. Wheel construction uses local dependencies without network access or build isolation. The wheel is built from tracked sources at the recorded commit. Every installed source entry must match. The wheel also has a generated `_revision.py` containing the verified source commit. The CLI reports this identifier when installed outside Git. A local `pip install .` without this marker can report an unknown revision. The default executable supports the deterministic fallback solver. The local-only option includes CasADi and the IPOPT plugin. [Calculate and apply all](APPLY.md) requires this solver. Without it, the application explains the missing component and refuses to publish a ZIP through this action. The original-line export remains available.

```powershell
.\tools\build-preview.ps1 -Python $python -Work $scratch -Output $preview -LocalSolver
.\tools\verify-preview.ps1 -Output $preview
```

`WHEEL-SHA256.txt` covers the wheel. `SHA256SUMS.txt` covers every file under `f1-ai` using names relative to that folder. The verifier checks the file inventory in both directions. The checksums can reveal damage or an unintended change. They cannot establish who published the build. Do not equate reproducible wheel output with a reproducible Windows binary.

### Runtime provenance

The preview targets x64 Windows 10 and later with the [system Universal CRT](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment?view=msvc-170). The builder limits the freezer's executable search path to Windows directories. It rejects native files from unreviewed sources and checks Windows x64 imports including delay imports. Review the [Microsoft runtime redistribution requirements](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files?view=msvc-170) separately.

Use a clean Python installation with consistent module versions and package metadata. The builder checks native modules and notices from the scientific wheels against their installed SHA-256 and size records, and matches Python runtime libraries to that interpreter. Installer logs and entry point tables are excluded from the copied package metadata. The optional solver has its own file inventory. `notices/runtime.json` lists the versions, native file digests, bootloader digest, imports, system dependencies and hashes of the packaged metadata. Dynamic plugin loading still needs a runtime test. These checks cover local consistency. They do not authenticate the upstream wheels or replace a license review.

## Portable folder

Keep the entire `f1-ai` directory together. Its `README.md`, `docs`, research protocols, license, third-party notices, runtime, local checksums and verifier travel with the executable. No source checkout, Python installation or wheel is needed to run it. Put reports and new track packages outside this directory. Verification checks for unexpected files as well as missing or changed files.

From the copied directory run the following in PowerShell. Use a trusted copy of the verifier. An independently supplied SHA-256 for `CHECKSUMS.sha256` can be passed as `-ManifestSha256`. Without it the check covers only consistency with the local inventory.

```powershell
.\VERIFY.ps1
.\f1-ai.exe --check-gui
.\f1-ai.exe benchmark --human
.\f1-ai.exe games
```

For the local solver variant run `.\f1-ai.exe --check-solver` too. Repeat the check after moving a folder. The 3.8.2 solver loader resolves the bundled IPOPT plugin by its absolute Windows path, including non-ASCII directory names. A successful check establishes runtime availability. It does not certify track performance, rights or publisher identity.

## Component review

| Boundary | Evidence | Remaining work before redistribution |
| --- | --- | --- |
| Python and GUI | The local interpreter license and discovered Tk license files are in `notices`. See [Python terms](https://www.python.org/psf/license/). | Review the exact runtime DLLs, Tcl, OpenSSL, zlib, libffi and Microsoft runtime notices. |
| NumPy and SciPy | The builder copies installed distribution notices, including numerical libraries where supplied. | Reconcile actual BLAS and compiler runtime DLLs against the notices. |
| PIT support | The local Windows preview copies the [embreex notice](https://github.com/trimesh/embreex/blob/main/LICENSE) and verifies three extensions and three companion DLLs from the [4.4.0 wheel](https://pypi.org/project/embreex/4.4.0/). | Check exact builds, sources, notices and obligations for [Embree](https://github.com/RenderKit/embree/blob/v4.4.0/LICENSE.txt), [oneTBB](https://github.com/uxlfoundation/oneTBB/blob/master/LICENSE.txt) and the bundled [VC++ runtime](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files?view=msvc-170). The wrapper notice alone does not clear these binaries. |
| Freezer | PyInstaller supplies a [license exception for bundled applications](https://pyinstaller.org/en/stable/license.html). The local package license is included. | Verify the particular bootloader and any custom hooks. |
| CasADi | Installed wheel metadata declares LGPL v3 or later. [Project license](https://github.com/casadi/casadi/blob/main/LICENSE.txt). The solver remains a separate, replaceable directory in `_internal/casadi`. | Verify the matching source, notices and replacement workflow before distribution. |
| IPOPT and sparse solvers | [IPOPT documentation](https://coin-or.github.io/Ipopt/) describes its EPL license. The local wheel ships EPL 2.0 notices under IPOPT and MUMPS and an EPL 1.0 notice under METIS. | Review the exact binaries, wrappers, upstream source and any additional linked components. A wrapper notice alone is insufficient. |
| Solver numerical runtime | OpenBLAS notice present. Inspect `notices/casadi/inventory.json` for direct native imports and hashes. | Confirm GCC runtime, MinGW and pthread records and the scope of any relevant [runtime exception](https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html). |

Some NumPy and embreex wheels both supply the same renamed C++ runtime DLL. The builder keeps the NumPy copy only if both wheel records match its bytes and the second staged copy is identical. The inventory records both paths under `shared_runtime`. The two-ray test exercises this layout independently of the solver.

The local option currently accepts the Windows CasADi 3.8.2 wheel. It verifies selected files against that installation's RECORD and checks the dependency graph before copying them. The 12 native files include only the selected extension, plugin and runtime dependencies. The inventory excludes other solver plugins. The extension requires the matching `python3.dll` stable ABI bridge, in addition to PyInstaller's `python314.dll`. The preview verifies the interpreter, records the bridge digest and runs `f1-ai.exe --check-solver` on a scalar problem with a Windows-only search path. RECORD is a local consistency check. It cannot authenticate an installation or grant redistribution rights. Do not publish the optional solver bundle, the base Windows preview or the game adapter until the outstanding reviews are complete.
