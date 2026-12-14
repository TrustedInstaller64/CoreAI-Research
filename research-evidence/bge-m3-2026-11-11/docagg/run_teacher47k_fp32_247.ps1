$ErrorActionPreference = "Stop"
$root = "Z:\CoreLibrary\CoreAI"
$env:TEMP = "$root\tmp"
$env:TMP = "$root\tmp"
$env:TORCH_HOME = "$root\cache\torch"
$env:HF_HOME = "$root\cache\huggingface"
$log = "$root\docagg\teacher47k_fp32_247.log"
$err = "$root\docagg\teacher47k_fp32_247.err"
$pidFile = "$root\docagg\teacher47k_fp32_247.pid"
$proc = Start-Process `
    -FilePath "$root\venv\Scripts\python.exe" `
    -ArgumentList @(
        "$root\docagg\gen_teacher_hf_docs.py",
        "--docs", "$root\docagg\full_docs\documents_100k.jsonl",
        "--tokenizer-dir", "$root\models\bge-m3",
        "--model-dir", "$root\models\bge-m3",
        "--out", "$root\docagg\teacher47k_fp32",
        "--threads", "32",
        "--dtype", "fp32",
        "--night-start", "0",
        "--night-end", "0"
    ) `
    -RedirectStandardOutput $log `
    -RedirectStandardError $err `
    -WindowStyle Hidden `
    -PassThru
$proc.PriorityClass = "BelowNormal"
$proc.Id | Out-File -Encoding ascii $pidFile
Write-Output ("started pid=" + $proc.Id)
$proc.WaitForExit()
Write-Output ("exited code=" + $proc.ExitCode)
