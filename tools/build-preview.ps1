param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Work,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$revision = git -C $root rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or (git -C $root status --porcelain -- src tools/windows.py)) {
    throw 'Build a clean source revision.'
}
if (Test-Path -LiteralPath (Join-Path $Output 'f1-ai')) { throw 'Choose a new output directory.' }
New-Item -ItemType Directory -Force -Path $Work,$Output | Out-Null
$env:PYINSTALLER_CONFIG_DIR = Join-Path $Work 'pyinstaller'
$env:PYTHONPATH = (Join-Path $root 'src') + ';' + $env:PYTHONPATH
& $Python -m PyInstaller --onedir --name f1-ai --noupx --log-level WARN --workpath $Work --specpath $Work --distpath $Output --paths (Join-Path $root 'src') --exclude-module casadi --exclude-module matplotlib --exclude-module PIL --exclude-module pytest --exclude-module IPython --exclude-module pandas --exclude-module torch --exclude-module warp (Join-Path $root 'tools/windows.py')
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
$bundle = Join-Path $Output 'f1-ai'
Copy-Item -LiteralPath (Join-Path $root 'LICENSE'),(Join-Path $root 'README.md') -Destination $bundle
Set-Content -LiteralPath (Join-Path $bundle 'REVISION.txt') -Value $revision -Encoding ascii
$env:PYTHONPATH = (Join-Path $root 'src') + ';' + $env:PYTHONPATH
& $Python (Join-Path $root 'tools/preview_notices.py') $bundle
if ($LASTEXITCODE -ne 0) { throw 'Could not collect notices.' }
Get-ChildItem -LiteralPath $bundle -File -Recurse | Sort-Object FullName | ForEach-Object {
    $relative = $_.FullName.Substring($bundle.Length + 1).Replace('\','/')
    (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() + '  ' + $relative
} | Set-Content -LiteralPath (Join-Path $Output 'SHA256SUMS.txt') -Encoding ascii
