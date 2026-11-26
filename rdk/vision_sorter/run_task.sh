#!/usr/bin/env bash
# 用法 bash run_task.sh preview | execute
set -e
mode="${1:-preview}"
if [[ "$mode" != "preview" && "$mode" != "execute" ]]; then
    echo '用法 bash run_task.sh preview | execute' >&2
    exit 2
fi
# 用户业务空间地址，可通过环境变量覆盖。
export VLM_BASE_URL="${VLM_BASE_URL:-https://ws-5mpqkofajak1094m.cn-beijing.maas.aliyuncs.com/compatible-mode/v1}"
export VLM_MODEL="${VLM_MODEL:-deepseek-v4.1-flash}"
for name in DASHSCOPE_API_KEY VLM_BASE_URL VLM_MODEL; do
    if [[ -z "${!name}" ]]; then
        echo "请设置环境变量 $name" >&2
        exit 2
    fi
done
source /opt/tros/humble/setup.bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "$mode" == "execute" ]]; then
    exec python3 sort_vision_node.py --ros-args \
        -p task_mode:=true -p task_execute:=true -p serial_sim:=false
fi
exec python3 sort_vision_node.py --ros-args \
    -p task_mode:=true -p task_execute:=false -p serial_sim:=true
