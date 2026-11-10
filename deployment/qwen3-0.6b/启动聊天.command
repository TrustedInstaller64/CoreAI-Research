#!/bin/zsh
set -euo pipefail
deployment_dir="${0:A:h}"
exec "$deployment_dir/venv/bin/python" "$deployment_dir/start_chat.py"
