[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

function Invoke-NativeStep {
    param(
        [Parameter(Mandatory)] [string] $Command,
        [Parameter(Mandatory)] [string[]] $Arguments
    )

    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Command $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

Push-Location $root
try {
    if (-not (Get-Command graphify -ErrorAction SilentlyContinue)) {
        throw 'graphify is required for architecture postflight but is not available.'
    }
    if (-not (Get-Command sentrux -ErrorAction SilentlyContinue)) {
        throw 'sentrux is required for architecture postflight but is not available.'
    }

    $graph = Join-Path $root 'graphify-out\graph.json'
    if (Test-Path -LiteralPath $graph) {
        Invoke-NativeStep graphify @('update', '.')
    }
    else {
        Invoke-NativeStep graphify @('.', '--no-viz')
    }
    Invoke-NativeStep sentrux @('check', '.')
    Invoke-NativeStep sentrux @('gate', '.')
}
finally {
    Pop-Location
}
