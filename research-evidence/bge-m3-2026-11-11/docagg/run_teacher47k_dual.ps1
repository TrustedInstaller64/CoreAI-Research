$ErrorActionPreference = "Stop"
$root = "Z:\CoreLibrary\CoreAI"
$env:TEMP = "$root\tmp"
$env:TMP = "$root\tmp"
$env:TORCH_HOME = "$root\cache\torch"
$env:HF_HOME = "$root\cache\huggingface"

$py = "$root\venv\Scripts\python.exe"
$script = "$root\docagg\gen_teacher_hf_docs.py"
$docs = "$root\docagg\full_docs\documents_100k.jsonl"
$model = "$root\models\bge-m3"
$out = "$root\docagg\teacher47k_fp32"

function Start-Worker($tag, $start, $limit, $threads) {
    $log = "$root\docagg\teacher47k_$tag.log"
    $err = "$root\docagg\teacher47k_$tag.err"
    $pidFile = "$root\docagg\teacher47k_$tag.pid"
    $proc = Start-Process `
        -FilePath $py `
        -ArgumentList @(
            $script,
            "--docs", $docs,
            "--tokenizer-dir", $model,
            "--model-dir", $model,
            "--out", $out,
            "--threads", "$threads",
            "--dtype", "fp32",
            "--start", "$start",
            "--limit", "$limit",
            "--night-start", "0",
            "--night-end", "0",
            "--final-tag", "_$tag"
        ) `
        -RedirectStandardOutput $log `
        -RedirectStandardError $err `
        -WindowStyle Hidden `
        -PassThru
    $proc.PriorityClass = "BelowNormal"
    $proc.Id | Out-File -Encoding ascii $pidFile
    Write-Host ("started $tag pid=" + $proc.Id)
    return $proc
}

$half = 23706
$pa = Start-Worker "A" 0 $half 16
$pb = Start-Worker "B" $half $half 16
$pa.WaitForExit()
$pb.WaitForExit()
Write-Output ("A exit=" + $pa.ExitCode + " B exit=" + $pb.ExitCode)
