param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Work,
    [Parameter(Mandatory)][string]$Output,
    [switch]$LocalSolver
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$revision = git -C $root rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -cnotmatch '^[0-9a-f]{40}$') { throw 'Missing source revision.' }
$changes = git -C $root status --porcelain --untracked-files=all
if ($LASTEXITCODE -ne 0 -or $changes) {
    throw 'Build a clean source revision.'
}
if ((Test-Path -LiteralPath $Output) -and (Get-ChildItem -LiteralPath $Output -Force)) {
    throw 'Choose a new output directory.'
}
New-Item -ItemType Directory -Force -Path $Work,$Output | Out-Null
$Work = (Resolve-Path -LiteralPath $Work).Path
$Output = (Resolve-Path -LiteralPath $Output).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $env:TMP = $Work
& $Python -B (Join-Path $root 'tools/build_wheel.py') $revision $Work $Output
if ($LASTEXITCODE -ne 0) { throw 'Wheel verification failed.' }
$env:PYINSTALLER_CONFIG_DIR = Join-Path $Work 'pyinstaller'
$Python = (Get-Command $Python -CommandType Application -ErrorAction Stop).Source
$frozen = Join-Path $Work 'frozen'
if (Test-Path -LiteralPath $frozen) { throw 'Choose a new build directory.' }
$oldPath = $env:PATH
$oldPythonPath = $env:PYTHONPATH
try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    $env:PYTHONPATH = (Join-Path $root 'src') + ';' + $oldPythonPath
    $pitLibs = & $Python -B -c "from importlib.metadata import distribution; print(distribution('embreex').locate_file('embreex.libs'))"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $pitLibs -PathType Container)) {
        throw 'Install the Windows embreex wheel from the pit extra.'
    }
    & $Python -m PyInstaller --copy-metadata embreex --hidden-import embreex.rtcore --add-binary "$pitLibs/*.dll:embreex.libs" --onedir --name f1-ai --noupx --log-level WARN --workpath $Work --specpath $Work --distpath $frozen --paths (Join-Path $root 'src') --exclude-module casadi --exclude-module matplotlib --exclude-module PIL --exclude-module pytest --exclude-module IPython --exclude-module pandas --exclude-module torch --exclude-module warp (Join-Path $root 'tools/windows.py')
    if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
} finally {
    $env:PATH = $oldPath
    $env:PYTHONPATH = $oldPythonPath
}
$bundle = Join-Path $Output 'f1-ai'
& $Python -B (Join-Path $root 'tools/preview_notices.py') $bundle --stage (Join-Path $frozen 'f1-ai')
if ($LASTEXITCODE -ne 0) { throw 'Could not stage Windows files.' }
Set-Content -LiteralPath (Join-Path $bundle 'REVISION.txt') -Value $revision -Encoding ascii
& $Python -B (Join-Path $root 'tools/collect_guides.py') $bundle
if ($LASTEXITCODE -ne 0) { throw 'Offline guide verification failed.' }
Copy-Item -LiteralPath (Join-Path $root 'tools/verify-preview.ps1') -Destination (Join-Path $bundle 'VERIFY.ps1')
if ($LocalSolver) {
    & $Python -B (Join-Path $root 'tools/collect_solver.py') $bundle
    if ($LASTEXITCODE -ne 0) { throw 'Solver collection failed.' }
}
& $Python -B (Join-Path $root 'tools/preview_notices.py') $bundle
if ($LASTEXITCODE -ne 0) { throw 'Runtime inventory or notice check failed.' }
& (Join-Path $bundle 'f1-ai.exe') --version
if ($LASTEXITCODE -ne 0) { throw 'Windows preview did not start.' }
$oldPath = $env:PATH
try {
    $env:PYTHONPATH = $null
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    & (Join-Path $bundle 'f1-ai.exe') --check-pit
    if ($LASTEXITCODE -ne 0) { throw 'PIT support failed in the isolated Windows preview.' }
    & (Join-Path $bundle 'f1-ai.exe') --check-gui
    if ($LASTEXITCODE -ne 0) { throw 'Desktop or child process failed in the isolated Windows preview.' }
    if ($LocalSolver) {
        & (Join-Path $bundle 'f1-ai.exe') --check-solver
        if ($LASTEXITCODE -ne 0) { throw 'IPOPT failed in the isolated Windows preview.' }
    }
} finally {
    $env:PATH = $oldPath
    $env:PYTHONPATH = $oldPythonPath
}
$inventory = Get-ChildItem -LiteralPath $bundle -File -Recurse -Force | Sort-Object FullName | ForEach-Object {
    if ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected file link.' }
    $relative = $_.FullName.Substring($bundle.Length + 1).Replace('\','/')
    (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() + '  ' + $relative
}
$inner = Join-Path $bundle 'CHECKSUMS.sha256'
$inventory | Set-Content -LiteralPath $inner -Encoding ascii
$innerHash = (Get-FileHash -LiteralPath $inner -Algorithm SHA256).Hash.ToLowerInvariant()
@($inventory) + @($innerHash + '  CHECKSUMS.sha256') | Set-Content -LiteralPath (Join-Path $Output 'SHA256SUMS.txt') -Encoding ascii
& (Join-Path $bundle 'VERIFY.ps1') -ManifestSha256 $innerHash
Write-Output "Portable inventory SHA256 $innerHash"
& (Join-Path $root 'tools/verify-preview.ps1') -Output $Output
