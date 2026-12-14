$ErrorActionPreference = "Stop"
$root = "Z:\CoreLibrary\CoreAI"
$env:TEMP = "$root\tmp"
$env:TMP = "$root\tmp"
$env:TORCH_HOME = "$root\cache\torch"
$env:PIP_CACHE_DIR = "$root\cache\pip"
$env:HF_HOME = "$root\cache\huggingface"
$py = "$root\venv\Scripts\python.exe"
$data = "$root\docagg\sample50\docagg_sample50.npz"
$out = "$root\docagg\sample50\train_win"
New-Item -ItemType Directory -Force $out | Out-Null
& $py "$root\docagg\train_pooler.py" `
    --data $data `
    --out $out `
    --epochs 300 `
    --batch-size 10 `
    --hidden 256 `
    --threads 16 `
    --patience 60 2>&1 | Tee-Object -FilePath "$out\train.log"
