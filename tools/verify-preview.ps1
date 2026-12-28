param(
    [string]$Output,
    [string]$ManifestSha256
)
$ErrorActionPreference = 'Stop'
$portable = -not $PSBoundParameters.ContainsKey('Output')
if ($portable) {
    $bundle = $PSScriptRoot
    $manifestName = 'CHECKSUMS.sha256'
    $manifest = Join-Path $bundle $manifestName
} else {
    $root = (Resolve-Path -LiteralPath $Output).Path
    $bundle = Join-Path $root 'f1-ai'
    $manifest = Join-Path $root 'SHA256SUMS.txt'
    $wheels = @(Get-ChildItem -LiteralPath $root -Filter '*.whl' -File)
    if ($wheels.Count -ne 1) { throw 'Expected one wheel.' }
    $wheel = $wheels[0]
    if ($wheel.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Invalid wheel.' }
    $wheelSum = (Get-FileHash -LiteralPath $wheel.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $wheelList = Join-Path $root 'WHEEL-SHA256.txt'
    if ((Get-Item -LiteralPath $wheelList).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Invalid wheel checksum file.' }
    if ((Get-Content -LiteralPath $wheelList -Raw).Trim() -cne ($wheelSum + '  ' + $wheel.Name)) {
        throw 'Wheel checksum mismatch.'
    }
}
foreach ($path in @($bundle, $manifest)) {
    if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw 'Unexpected reparse point.'
    }
}
if ($PSBoundParameters.ContainsKey('ManifestSha256')) {
    if ($ManifestSha256 -notmatch '^[0-9a-f]{64}$' -or
        (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash -ne $ManifestSha256) {
        throw 'Inventory digest differs from the trusted value.'
    }
}
$expected = [System.Collections.Generic.Dictionary[string,string]]::new([StringComparer]::Ordinal)
foreach ($line in Get-Content -LiteralPath $manifest) {
    if ($line -cnotmatch '^([0-9a-f]{64})  (.+)$') { throw 'Malformed checksum record.' }
    $expected.Add($Matches[2],$Matches[1])
}
$requirements = @('f1-ai.exe', 'REVISION.txt', 'LICENSE', 'README.md')
if ($portable -or $expected.ContainsKey('CHECKSUMS.sha256')) {
    $requirements += @('VERIFY.ps1', 'docs/DESKTOP.md')
}
foreach ($required in $requirements) {
    if (-not $expected.ContainsKey($required)) { throw "Missing $required in the inventory." }
}
$count = $expected.Count
# Inventory actual files. Never open a path taken from a checksum document.
foreach ($item in Get-ChildItem -LiteralPath $bundle -Recurse -Force) {
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unexpected reparse point.' }
    if ($item.PSIsContainer) { continue }
    $name = $item.FullName.Substring($bundle.Length + 1).Replace('\','/')
    if ($portable -and $name -ceq $manifestName) { continue }
    if (-not $expected.ContainsKey($name)) { throw "Extra file $name" }
    $digest = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($digest -cne $expected[$name]) { throw "Checksum mismatch for $name" }
    [void]$expected.Remove($name)
}
if ($expected.Count) { throw "Missing $($expected.Count) files." }
if ($portable) { Write-Output "Verified $count portable files." }
else { Write-Output "Verified $count Windows files and $($wheel.Name)" }
