# Creator Beta 1 for Windows x64

The distribution scope is defined in [the review](../docs/DISTRIBUTION.md).
Build from a clean checkout with Python 3.14, NumPy and the Windows .NET Framework 4.8 compiler. Supply two unused directories on a local disk.

```powershell
& $python -B tools/build_creator.py $work $output
Get-FileHash (Join-Path $output 'Racing-AI-Creator-Beta-1.zip') -Algorithm SHA256
```

The builder uses a fixed list of tracked sources, reads their Git blobs, verifies local file contents, synthesizes the example and compiles the C# source. It embeds the inventory and the dependency pins in the launcher. Inspect the complete allowlist after any source change. Pattern checks supplement manual review. Signing and authenticity are separate from digest verification. A fresh compilation may have a different timestamp or module ID.

## Dependency review

The ZIP supplies MIT sources and an original launcher compiled against framework assemblies. The framework is supplied by Windows. The CPython and NumPy archives are acquired by the recipient. No package manager, registry change, PATH edit, game installation, editor or administrative installation is needed. The companion full build and cached dependencies are excluded from this delivery.

Check each pin against the official [Windows Python distribution index](https://www.python.org/ftp/python/index-windows.json) and [NumPy wheel metadata](https://pypi.org/pypi/numpy/2.5.3/json) before changing versions. Use the x64 CPython archive with Tk and the matching CPython 3.14 Windows x64 wheel. Inspect the licenses in both downloaded archives. Review the [Python license](https://www.python.org/psf/license/) and [NumPy license](https://numpy.org/doc/stable/license.html). The publisher's notices for bundled components remain inside the extracted directories. Neither initial hash verification nor embedded checksums harden a compromised Windows account. The installed runtime is trusted like other programs installed by that user.

## Acceptance checks

Use a fresh Windows Sandbox with no installed Python, a read-only input directory and a separate output directory. First verify the digest outside the guest. Extract the actual delivery ZIP in the guest. Run each check in a new writable directory. The explicit test command authorizes fetching missing dependencies.

```powershell
& $creator --install-and-check
& $creator --check
```

The check renders the English and Russian UI, exercises the linked plot and runs the same exporter as the Save button. It verifies the 600-station example, four deceleration zones and total time within ten microseconds of 36.05437657 s. Check that the input CSV is intact. Try a short path with spaces and Cyrillic characters.

Repeat in a new guest with networking disabled. Put the two original archives in Offline beside the launcher. A modified archive must prevent installation. Restore the exact file and retry. Rename Offline after setup and repeat the check. Compare the extracted CSV and JSON from the two installations byte for byte. Ignore ZIP time metadata. In a separate disposable copy, change a packaged module and check that the launcher stops before running it.

Keep the software ZIP separate from all test artifacts. Do not upload test logs or local profiles automatically.
