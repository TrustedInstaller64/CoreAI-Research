# NUMA-aware teacher launcher.
#
# Why: one PyTorch process is often confined to one NUMA node / processor
# group on Windows. This script starts one worker per NUMA node, pins each
# worker (and its Python child) to that node's processors, and splits the
# document range. Each worker loads its own FP32 model copy, so weights and
# activations are first-touched on the local node.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_teacher47k_numa.ps1
#   powershell ... -File run_teacher47k_numa.ps1 -DryRun
#   powershell ... -File run_teacher47k_numa.ps1 -ThreadsPerNode 16
#   powershell ... -File run_teacher47k_numa.ps1 -NodeMasks "0x0000FFFF","0xFFFF0000" -NodeThreads 16,16
#
# Per-document .npy checkpoints make a stop/restart safe.
[CmdletBinding()]
param(
    [string]$Root = "Z:\CoreLibrary\CoreAI",
    [string]$Docs = "",
    [string]$ModelDir = "",
    [string]$OutDir = "",
    [int]$TotalDocs = 0,
    [int]$ThreadsPerNode = 0,
    [string[]]$NodeMasks = @(),
    [int[]]$NodeThreads = @(),
    [switch]$NoAffinity,
    [switch]$UseKmpAffinity,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Log([string]$Message) {
    $line = "{0} {1}" -f (Get-Date).ToString("o"), $Message
    Add-Content -Path $script:LauncherLog -Value $line -Encoding UTF8
    Write-Host $line
}

function Convert-MaskValue($Value) {
    if ($null -eq $Value) { return [uint64]0 }
    if ($Value -is [string]) {
        $s = $Value.Trim()
        if ($s.StartsWith("0x", [System.StringComparison]::OrdinalIgnoreCase)) {
            return [Convert]::ToUInt64($s.Substring(2), 16)
        }
        $dec = [uint64]0
        if ([uint64]::TryParse($s, [ref]$dec)) { return $dec }
        return [Convert]::ToUInt64($s, 16)
    }
    return [uint64]$Value
}

function Format-Mask([uint64]$Mask) {
    return ("0x{0:X}" -f $Mask)
}

function Get-DocCount([string]$Path) {
    $reader = [System.IO.File]::OpenText($Path)
    try {
        $n = 0
        while ($null -ne $reader.ReadLine()) { $n++ }
        return $n
    }
    finally {
        $reader.Close()
    }
}

function Quote-Arg([string]$Value) {
    if ($Value -match '\s') { return ('"' + $Value + '"') }
    return $Value
}

if (-not $Docs) { $Docs = Join-Path $Root "docagg\full_docs\documents_100k.jsonl" }
if (-not $ModelDir) { $ModelDir = Join-Path $Root "models\bge-m3" }
if (-not $OutDir) { $OutDir = Join-Path $Root "docagg\teacher47k_fp32" }

$py = Join-Path $Root "venv\Scripts\python.exe"
$teacherScript = Join-Path $Root "docagg\gen_teacher_hf_docs.py"
$wrapper = Join-Path $Root "docagg\run_teacher_worker.ps1"
$mergeScript = Join-Path $Root "docagg\merge_teacher_shards.py"
$psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"

foreach ($required in @($Docs, $py, $teacherScript, $wrapper, $mergeScript, $psExe)) {
    if (-not (Test-Path $required)) { throw "missing required file: $required" }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$script:LauncherLog = Join-Path $OutDir "teacher47k_numa_launcher.log"
Log "launcher start root=$Root docs=$Docs out=$OutDir"

if ($TotalDocs -le 0) {
    Log "counting documents in $Docs (this reads the JSONL once)"
    $TotalDocs = Get-DocCount $Docs
}
if ($TotalDocs -le 0) { throw "document count is zero: $Docs" }
Log "total_docs=$TotalDocs"

$nodes = @()
if ($NodeMasks.Count -gt 0) {
    for ($i = 0; $i -lt $NodeMasks.Count; $i++) {
        $mask = Convert-MaskValue $NodeMasks[$i]
        $count = 0
        if ($NodeThreads.Count -gt $i) { $count = $NodeThreads[$i] }
        elseif ($ThreadsPerNode -gt 0) { $count = $ThreadsPerNode }
        $nodes += [pscustomobject]@{
            NodeNumber = $i
            ProcessorMask = $mask
            ProcessorCount = $count
        }
    }
}
else {
    try {
        $cimNodes = @(Get-CimInstance -ClassName Win32_NumaNode -ErrorAction Stop | Sort-Object NodeNumber)
    }
    catch {
        throw "Win32_NumaNode unavailable ($($_.Exception.Message)). Run diagnose_numa.ps1, then pass -NodeMasks and -NodeThreads explicitly."
    }
    if ($cimNodes.Count -eq 0) {
        throw "Win32_NumaNode returned no nodes. Run diagnose_numa.ps1, then pass -NodeMasks and -NodeThreads explicitly."
    }
    foreach ($n in $cimNodes) {
        $mask = Convert-MaskValue $n.ProcessorMask
        $count = 0
        if ($null -ne $n.NumberOfProcessors) { $count = [int]$n.NumberOfProcessors }
        $nodes += [pscustomobject]@{
            NodeNumber = [int]$n.NodeNumber
            ProcessorMask = $mask
            ProcessorCount = $count
        }
    }
}

$dups = @($nodes | Group-Object NodeNumber | Where-Object { $_.Count -gt 1 })
if ($dups.Count -gt 0) {
    throw "duplicate NUMA node numbers returned (processor groups?). Run diagnose_numa.ps1 and use -NodeMasks/-NodeThreads explicitly."
}

$cs = Get-CimInstance -ClassName Win32_ComputerSystem
$totalLogical = [int]$cs.NumberOfLogicalProcessors
Log "logical_processors=$totalLogical numa_workers=$($nodes.Count)"
if ($totalLogical -gt 64) {
    throw "more than 64 logical processors ($totalLogical): Windows puts this process in one processor group, and Process.ProcessorAffinity cannot address another group. This launcher is not safe for this machine. Run diagnose_numa.ps1; use one worker per processor group manually (for example start /node) or a group-aware launcher."
}

if (-not $NoAffinity) {
    $used = [uint64]0
    foreach ($node in $nodes) {
        if ($node.ProcessorMask -eq 0) { continue }
        if (($used -band $node.ProcessorMask) -ne 0) {
            throw ("overlapping node masks: node {0} mask {1} overlaps a previous node. Run diagnose_numa.ps1 and pass correct -NodeMasks." -f $node.NodeNumber, (Format-Mask $node.ProcessorMask))
        }
        $used = $used -bor $node.ProcessorMask
    }
}

for ($i = 0; $i -lt $nodes.Count; $i++) {
    $threads = 0
    if ($ThreadsPerNode -gt 0) { $threads = $ThreadsPerNode }
    elseif ($NodeThreads.Count -gt $i) { $threads = $NodeThreads[$i] }
    elseif ($nodes[$i].ProcessorCount -gt 0) { $threads = $nodes[$i].ProcessorCount }
    else { $threads = 1 }
    if ($threads -lt 1) { $threads = 1 }
    $nodes[$i] = $nodes[$i] | Add-Member -NotePropertyName Threads -NotePropertyValue $threads -Force -PassThru
    Log ("node={0} mask={1} processors={2} threads={3}" -f $nodes[$i].NodeNumber, (Format-Mask $nodes[$i].ProcessorMask), $nodes[$i].ProcessorCount, $threads)
    if (-not $NoAffinity -and $nodes[$i].ProcessorMask -eq 0) {
        Log ("WARNING node={0} has mask=0; affinity is not pinned and workers may overlap" -f $nodes[$i].NodeNumber)
    }
}

$n = $nodes.Count
$workers = @()
$failedNodes = @()

for ($i = 0; $i -lt $n; $i++) {
    $node = $nodes[$i]
    $start = [int]([math]::Floor(([double]$i * $TotalDocs) / $n))
    $end = [int]([math]::Floor(([double]($i + 1) * $TotalDocs) / $n))
    $limit = $end - $start
    if ($limit -le 0) {
        Log ("skip node={0}: empty document range" -f $node.NodeNumber)
        continue
    }

    $maskHex = "0"
    if (-not $NoAffinity -and $node.ProcessorMask -ne 0) {
        $maskHex = Format-Mask $node.ProcessorMask
    }
    $tag = "_N$($node.NodeNumber)"
    $nodeLog = Join-Path $OutDir ("teacher47k_numa_{0}.log" -f $node.NodeNumber)
    $nodeErr = Join-Path $OutDir ("teacher47k_numa_{0}.err" -f $node.NodeNumber)

    $argList = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", (Quote-Arg $wrapper),
        "-Node", "$($node.NodeNumber)",
        "-MaskHex", $maskHex,
        "-Threads", "$($node.Threads)",
        "-Python", (Quote-Arg $py),
        "-TeacherScript", (Quote-Arg $teacherScript),
        "-Docs", (Quote-Arg $Docs),
        "-ModelDir", (Quote-Arg $ModelDir),
        "-OutDir", (Quote-Arg $OutDir),
        "-Start", "$start",
        "-Limit", "$limit",
        "-Tag", $tag
    )
    if ($UseKmpAffinity) { $argList += "-UseKmpAffinity" }

    if ($DryRun) {
        Log ("DRYRUN node={0} mask={1} threads={2} start={3} limit={4} tag={5}" -f $node.NodeNumber, $maskHex, $node.Threads, $start, $limit, $tag)
        continue
    }

    try {
        $proc = Start-Process -FilePath $psExe `
            -ArgumentList $argList `
            -RedirectStandardOutput $nodeLog `
            -RedirectStandardError $nodeErr `
            -WindowStyle Hidden `
            -PassThru
        try { $proc.PriorityClass = "BelowNormal" } catch { }
        $workers += [pscustomobject]@{
            Node = $node.NodeNumber
            Proc = $proc
            Log = $nodeLog
            Err = $nodeErr
            Start = $start
            Limit = $limit
        }
        Log ("started node={0} wrapper_pid={1} docs={2}..{3}" -f $node.NodeNumber, $proc.Id, $start, ($start + $limit - 1))
    }
    catch {
        Log ("FAILED to start node={0}: {1}" -f $node.NodeNumber, $_)
        $failedNodes += $node.NodeNumber
    }
}

if ($DryRun) {
    Log "dry run complete; no workers started"
    exit 0
}

foreach ($w in $workers) {
    try {
        $w.Proc.WaitForExit()
        $code = $w.Proc.ExitCode
    }
    catch {
        $code = -1
    }
    Log ("finished node={0} exit={1}" -f $w.Node, $code)
    if ($code -ne 0) { $failedNodes += $w.Node }
}

if ($failedNodes.Count -gt 0) {
    Log ("not merging: failed node(s) " + (($failedNodes | Sort-Object -Unique) -join ","))
    exit 1
}

$npzInputs = @()
foreach ($node in $nodes) {
    $p = Join-Path $OutDir ("teacher_dense_N{0}.npz" -f $node.NodeNumber)
    if (Test-Path $p) { $npzInputs += $p }
    else { Log "missing shard npz: $p" }
}
if ($npzInputs.Count -ne $nodes.Count) {
    Log "not merging: one or more shard npz files are missing"
    exit 1
}

$mergeOut = Join-Path $OutDir "teacher_dense_all.npz"
$mergeManifest = Join-Path $OutDir "teacher_dense_all_manifest.json"
$mergeLog = Join-Path $OutDir "teacher47k_merge.log"
$mergeErr = Join-Path $OutDir "teacher47k_merge.err"
Log ("merging {0} shard(s) -> {1}" -f $npzInputs.Count, $mergeOut)
$mergeArgs = @($mergeScript, "--inputs") + $npzInputs + @("--out", $mergeOut, "--expected", "$TotalDocs", "--manifest", $mergeManifest)
$mergeArgs = @($mergeArgs | ForEach-Object { Quote-Arg $_ })
$mergeProc = Start-Process -FilePath $py `
    -ArgumentList $mergeArgs `
    -RedirectStandardOutput $mergeLog `
    -RedirectStandardError $mergeErr `
    -WindowStyle Hidden `
    -Wait `
    -PassThru
if ($mergeProc.ExitCode -ne 0) {
    Log ("merge failed (exit {0}); see {1} and {2}" -f $mergeProc.ExitCode, $mergeLog, $mergeErr)
    exit 1
}

Log "done"
exit 0
