# Read-only NUMA / affinity diagnostic for the Windows teacher machine.
# Run in an elevated or normal PowerShell; no process is started or stopped.
[CmdletBinding()]
param()

$ErrorActionPreference = "Continue"

Write-Host "=== ComputerSystem ==="
Get-CimInstance -ClassName Win32_ComputerSystem |
    Select-Object Manufacturer, Model, NumberOfProcessors, NumberOfLogicalProcessors |
    Format-List

Write-Host "=== Processors (sockets) ==="
Get-CimInstance -ClassName Win32_Processor |
    Select-Object DeviceID, Name, NumberOfCores, NumberOfLogicalProcessors, SocketDesignation |
    Format-Table -AutoSize

Write-Host "=== NUMA nodes ==="
try {
    Get-CimInstance -ClassName Win32_NumaNode -ErrorAction Stop |
        Sort-Object NodeNumber |
        Select-Object NodeNumber, NumberOfProcessors, MaximumNumberOfProcessors, ProcessorMask |
        Format-Table -AutoSize
}
catch {
    Write-Host ("Win32_NumaNode unavailable: " + $_.Exception.Message)
}

Write-Host "=== Processor groups / node masks (kernel32) ==="
try {
    if (-not ("ProcGroups.Native" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace ProcGroups {
    public static class Native {
        [DllImport("kernel32.dll")] public static extern ushort GetActiveProcessorGroupCount();
        [DllImport("kernel32.dll")] public static extern uint GetActiveProcessorCount(ushort GroupNumber);
        [DllImport("kernel32.dll")] public static extern bool GetNumaHighestNodeNumber(out uint HighestNodeNumber);
        [DllImport("kernel32.dll")] public static extern bool GetNumaNodeProcessorMaskEx(ushort Node, out GROUP_AFFINITY GroupMask);
        [StructLayout(LayoutKind.Sequential)]
        public struct GROUP_AFFINITY {
            public UInt64 Mask;
            public ushort Group;
            public ushort Reserved0;
            public ushort Reserved1;
            public ushort Reserved2;
        }
    }
}
"@
    }
    $groupCount = [ProcGroups.Native]::GetActiveProcessorGroupCount()
    Write-Host ("processor_groups={0}" -f $groupCount)
    for ($g = 0; $g -lt $groupCount; $g++) {
        $active = [ProcGroups.Native]::GetActiveProcessorCount([uint16]$g)
        Write-Host ("  group {0}: active_logical={1}" -f $g, $active)
    }
    $highest = [uint32]0
    if ([ProcGroups.Native]::GetNumaHighestNodeNumber([ref]$highest)) {
        for ($node = 0; $node -le $highest; $node++) {
            $ga = New-Object ProcGroups.Native+GROUP_AFFINITY
            if ([ProcGroups.Native]::GetNumaNodeProcessorMaskEx([uint16]$node, [ref]$ga)) {
                Write-Host ("  numa_node {0}: group={1} mask=0x{2:X}" -f $node, $ga.Group, $ga.Mask)
            }
        }
    }
}
catch {
    Write-Host ("processor group query unavailable: " + $_.Exception.Message)
}

Write-Host "=== Current PowerShell process affinity ==="
try {
    $self = [System.Diagnostics.Process]::GetCurrentProcess()
    Write-Host ("pid={0} affinity=0x{1:X}" -f $self.Id, $self.ProcessorAffinity.ToInt64())
}
catch {
    Write-Host ("affinity unavailable: " + $_.Exception.Message)
}

Write-Host "=== Python processes ==="
$pythonProcs = @(Get-CimInstance -ClassName Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue)
if ($pythonProcs.Count -eq 0) {
    Write-Host "(none)"
}
foreach ($p in $pythonProcs) {
    Write-Host ("pid={0} parent={1}" -f $p.ProcessId, $p.ParentProcessId)
    try {
        $dotnet = Get-Process -Id $p.ProcessId -ErrorAction Stop
        Write-Host ("  affinity=0x{0:X} priority={1}" -f $dotnet.ProcessorAffinity.ToInt64(), $dotnet.PriorityClass)
    }
    catch {
        Write-Host "  affinity=<unavailable>"
    }
    if ($p.CommandLine) {
        Write-Host ("  cmd=" + $p.CommandLine)
    }
}

Write-Host "=== Scheduled task ==="
try {
    Get-ScheduledTask -TaskName "CoreAI-Teacher47k" -ErrorAction Stop |
        Select-Object TaskName, State |
        Format-List
    Get-ScheduledTaskInfo -TaskName "CoreAI-Teacher47k" -ErrorAction Stop |
        Select-Object LastRunTime, LastTaskResult |
        Format-List
}
catch {
    Write-Host "(task CoreAI-Teacher47k not found)"
}
