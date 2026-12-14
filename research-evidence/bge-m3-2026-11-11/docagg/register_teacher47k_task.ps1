# Register the teacher job at startup.
#
# Default launcher is the NUMA-aware one. Pass
#   -Launcher run_teacher47k_service.ps1
# to return to the old single-worker service script.
#
# If the task is currently running, stop it first:
#   powershell -NoProfile -ExecutionPolicy Bypass -File stop_teacher47k.ps1
[CmdletBinding()]
param(
    [string]$Launcher = "run_teacher47k_numa.ps1",
    [string]$UserId = "$env:COMPUTERNAME\$env:USERNAME"
)

$ErrorActionPreference = "Stop"
$root = "Z:\CoreLibrary\CoreAI"
$exe = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$script = "$root\docagg\$Launcher"
$taskName = "CoreAI-Teacher47k"

if (-not (Test-Path $script)) {
    throw "launcher not found: $script"
}

$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing -and $existing.State -eq "Running") {
    throw "task $taskName is running. Run stop_teacher47k.ps1 first, then re-register."
}

$action = New-ScheduledTaskAction `
    -Execute $exe `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$script`"" `
    -WorkingDirectory "$root\docagg"
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal `
    -UserId $UserId `
    -LogonType S4U `
    -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 5) `
    -MultipleInstances IgnoreNew
Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $trigger `
    -Principal $principal `
    -Settings $settings `
    -Force | Select-Object TaskName,State
Start-ScheduledTask -TaskName $taskName
Start-Sleep -Seconds 5
Get-ScheduledTask -TaskName $taskName |
    Select-Object TaskName,State
Get-ScheduledTaskInfo -TaskName $taskName |
    Select-Object LastRunTime,LastTaskResult
Get-ScheduledTask -TaskName $taskName |
    Select-Object -ExpandProperty Actions |
    Format-List Execute,Arguments,WorkingDirectory
