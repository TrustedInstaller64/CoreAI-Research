# One teacher worker: pin this process to a NUMA node, then run Python.
# The Python child inherits the processor affinity mask.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][int]$Node,
    [Parameter(Mandatory = $true)][string]$MaskHex,
    [Parameter(Mandatory = $true)][int]$Threads,
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$TeacherScript,
    [Parameter(Mandatory = $true)][string]$Docs,
    [Parameter(Mandatory = $true)][string]$ModelDir,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [Parameter(Mandatory = $true)][int]$Start,
    [Parameter(Mandatory = $true)][int]$Limit,
    [string]$Tag = "",
    [switch]$UseKmpAffinity
)

$ErrorActionPreference = "Stop"

if (-not $Tag) { $Tag = "_N$Node" }

$env:OMP_NUM_THREADS = "$Threads"
$env:MKL_NUM_THREADS = "$Threads"
$env:OPENBLAS_NUM_THREADS = "$Threads"
$env:NUMEXPR_NUM_THREADS = "$Threads"
if ($UseKmpAffinity) {
    $env:KMP_AFFINITY = "granularity=fine,compact,1,0"
    $env:KMP_BLOCKTIME = "1"
}

$mask = [uint64]0
if ($MaskHex) {
    try {
        $hex = $MaskHex.Trim()
        if ($hex.StartsWith("0x", [System.StringComparison]::OrdinalIgnoreCase)) {
            $hex = $hex.Substring(2)
        }
        $mask = [Convert]::ToUInt64($hex, 16)
    }
    catch {
        [Console]::Error.WriteLine(("failed to parse affinity node={0} mask={1}: {2}" -f $Node, $MaskHex, $_))
        exit 2
    }
}

if ($mask -ne 0) {
    try {
        $bytes = [System.BitConverter]::GetBytes($mask)
        $signed = [System.BitConverter]::ToInt64($bytes, 0)
        $current = [System.Diagnostics.Process]::GetCurrentProcess()
        $current.ProcessorAffinity = [IntPtr]$signed
        Write-Host ("worker node={0} affinity=0x{1:X} threads={2}" -f $Node, $mask, $Threads)
    }
    catch {
        [Console]::Error.WriteLine(("failed to set affinity node={0} mask=0x{1:X}: {2}" -f $Node, $mask, $_))
        exit 2
    }
}
else {
    Write-Host ("worker node={0} affinity=<all> threads={1}" -f $Node, $Threads)
}

$pidFile = Join-Path $OutDir ("teacher47k_numa_{0}.pid" -f $Node)
$pyArgs = @(
    $TeacherScript,
    "--docs", $Docs,
    "--tokenizer-dir", $ModelDir,
    "--model-dir", $ModelDir,
    "--out", $OutDir,
    "--threads", "$Threads",
    "--dtype", "fp32",
    "--start", "$Start",
    "--limit", "$Limit",
    "--night-start", "0",
    "--night-end", "0",
    "--final-tag", $Tag,
    "--pid-file", $pidFile
)

& $Python @pyArgs
exit $LASTEXITCODE
