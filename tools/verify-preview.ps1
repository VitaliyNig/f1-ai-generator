param([Parameter(Mandatory)][string]$Output)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $Output).Path
$bundle = Join-Path $root 'f1-ai'
$wheels = @(Get-ChildItem -LiteralPath $root -Filter '*.whl' -File)
if ($wheels.Count -ne 1) { throw 'Expected one wheel.' }
$wheel = $wheels[0]
$wheelSum = (Get-FileHash -LiteralPath $wheel.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
if ((Get-Content -LiteralPath (Join-Path $root 'WHEEL-SHA256.txt') -Raw).Trim() -cne ($wheelSum + '  ' + $wheel.Name)) {
    throw 'Wheel checksum mismatch.'
}
$expected = [System.Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
foreach ($line in Get-Content -LiteralPath (Join-Path $root 'SHA256SUMS.txt')) {
    if ($line -cnotmatch '^([0-9a-f]{64})  (.+)$') { throw 'Malformed checksum record.' }
    $expected.Add($Matches[2],$Matches[1])
}
if (-not $expected.ContainsKey('f1-ai.exe') -or -not $expected.ContainsKey('REVISION.txt')) {
    throw 'Missing executable or revision.'
}
$count = $expected.Count
# Inventory actual files. Never open a path taken from a checksum document.
foreach ($item in Get-ChildItem -LiteralPath $bundle -Recurse -Force) {
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected reparse point.' }
    if ($item.PSIsContainer) { continue }
    $name = $item.FullName.Substring($bundle.Length + 1).Replace('\','/')
    if (-not $expected.ContainsKey($name)) { throw "Extra file $name" }
    $digest = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($digest -cne $expected[$name]) { throw "Checksum mismatch for $name" }
    [void]$expected.Remove($name)
}
if ($expected.Count) { throw "Missing $($expected.Count) files." }
Write-Output "Verified $count Windows files and $($wheel.Name)"
