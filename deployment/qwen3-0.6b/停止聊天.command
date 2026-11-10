#!/bin/zsh
set -euo pipefail
deployment_dir="${0:A:h}"
pid_file="$deployment_dir/logs/server.pid"
if [[ ! -f "$pid_file" ]]; then
  print "本地聊天服务未运行。"
  exit 0
fi
server_pid="$(cat "$pid_file")"
[[ "$server_pid" == <-> ]] || exit 1
expected_path="$deployment_dir/cache/swift-build/out/Products/Release/llm-server"
if [[ "$(/bin/ps -p "$server_pid" -o comm=)" == "$expected_path" ]]; then
  /bin/kill -TERM "$server_pid"
  print "已请求停止本地聊天，启动器会同时关闭网页服务。"
else
  print "记录的进程已变化，未执行停止操作。"
fi
