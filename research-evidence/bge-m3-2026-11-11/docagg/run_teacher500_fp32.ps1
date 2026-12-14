$ErrorActionPreference = "Stop"
$root = "Z:\CoreLibrary\CoreAI"
$env:TEMP = "$root\tmp"
$env:TMP = "$root\tmp"
$env:TORCH_HOME = "$root\cache\torch"
$env:HF_HOME = "$root\cache\huggingface"
$log = "$root\docagg\teacher500_fp32.log"
$err = "$root\docagg\teacher500_fp32.err"
$pidFile = "$root\docagg\teacher500_fp32.pid"
$proc = Start-Process `
    -FilePath "$root\venv\Scripts\python.exe" `
    -ArgumentList @(
        "$root\docagg\gen_teacher_hf.py",
        "--sample-dir", "$root\docagg\teacher500",
        "--model-dir", "$root\models\bge-m3",
        "--out", "$root\docagg\teacher500_fp32",
        "--threads", "32",
        "--dtype", "fp32"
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
