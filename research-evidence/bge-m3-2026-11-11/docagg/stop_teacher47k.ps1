# Stop the teacher job safely.
#
# It stops the scheduled task first, then stops only Python processes whose
# PID files exist AND whose command line contains gen_teacher_hf_docs.py and
# teacher47k. Per-document .npy checkpoints make a restart safe.
#
# Use -WhatIf to preview.
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$Root = "Z:\CoreLibrary\CoreAI"
)

$ErrorActionPreference = "Continue"
$taskName = "CoreAI-Teacher47k"

$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($task) {
    if ($PSCmdlet.ShouldProcess($taskName, "Stop scheduled task")) {
        Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
        Write-Host "stopped scheduled task: $taskName"
    }
}
else {
    Write-Host "scheduled task not found: $taskName"
}

$out = Join-Path $Root "docagg\teacher47k_fp32"
$pidFiles = @()
if (Test-Path $out) {
    $pidFiles += @(Get-ChildItem -Path $out -Filter "teacher47k_numa_*.pid" -File -ErrorAction SilentlyContinue)
}
$legacy = @(
    (Join-Path $Root "docagg\teacher47k_service.pid"),
    (Join-Path $Root "docagg\teacher47k_A.pid"),
    (Join-Path $Root "docagg\teacher47k_B.pid"),
    (Join-Path $Root "docagg\teacher47k_fp32.pid"),
    (Join-Path $Root "docagg\teacher47k_fp32_247.pid")
)
foreach ($p in $legacy) {
    if (Test-Path $p) { $pidFiles += @(Get-Item $p) }
}

if ($pidFiles.Count -eq 0) {
    Write-Host "no PID files found; run diagnose_numa.ps1 and inspect python.exe manually"
    exit 0
}

$stopped = 0
$seen = @{}
foreach ($file in $pidFiles) {
    if ($seen.ContainsKey($file.FullName)) { continue }
    $seen[$file.FullName] = $true

    $text = Get-Content -Path $file.FullName -ErrorAction SilentlyContinue | Select-Object -First 1
    $procId = 0
    if (-not [int]::TryParse($text, [ref]$procId)) {
        Write-Host ("skip {0}: not a pid" -f $file.Name)
        continue
    }
    $proc = Get-CimInstance -ClassName Win32_Process -Filter "ProcessId=$procId" -ErrorAction SilentlyContinue
    if (-not $proc) {
        Write-Host ("skip {0}: pid {1} not running" -f $file.Name, $procId)
        continue
    }
    if ($proc.Name -notmatch '^python') {
        Write-Host ("skip {0}: pid {1} is {2}" -f $file.Name, $procId, $proc.Name)
        continue
    }
    if (-not $proc.CommandLine -or $proc.CommandLine -notmatch 'gen_teacher_hf_docs\.py' -or $proc.CommandLine -notmatch 'teacher47k') {
        Write-Host ("skip {0}: pid {1} is not the teacher job" -f $file.Name, $procId)
        continue
    }

    if ($PSCmdlet.ShouldProcess("pid $procId", "Stop teacher worker")) {
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        Write-Host ("stopped pid {0} ({1})" -f $procId, $file.Name)
        $stopped++
    }
}

Write-Host ("stopped {0} teacher worker(s)" -f $stopped)
