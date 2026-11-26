# CoreXY 百炼语言任务接入

本次实现第一阶段的语言选物和抓取排序。图像与文字通过百炼兼容接口进行规划，RDK 使用当前帧定位目标并调用现有 STM32 抓放指令。

## 当前能力

- 输入“先抓绿色圆柱，再抓绿色球”等指令，模型返回按顺序排列的场景物体编号。
- 支持从当前场景中选择指定数量、指定形状、指定颜色及图像位置关系的目标。具体指令理解效果需要真机调用验证。
- 每步执行前按形状、颜色和位置重新匹配目标，使用新图像计算坐标。
- 当前协议由固件决定默认放置位置。包含任意摆放位置、旋转或推物要求的指令会要求模型返回 `unsupported`。
- 默认配置只启用了绿色，其他颜色需先完成 HSV 阈值联调再启用。
- 本版任务模式使用 `USE_LOCAL_DETECTION=True` 的本地同帧检测路径。

## 文件部署

将以下文件放到板端 `/root/vision_ws/vision_sorter/`，部署前备份原主节点。

```text
sort_vision_node.py
scene_builder.py
vlm_client.py
task_manager.py
run_task.sh
LANGUAGE_TASKS.md
```

运行环境沿用现有 ROS 2、OpenCV、NumPy 和 pyserial。HTTP 客户端使用 Python 标准库。

## 配置百炼

在 RDK 的 Bash 终端设置以下变量。API Key、模型权限和 Base URL 要对应同一地域与业务空间。Base URL 填兼容接口根地址，程序会追加 `/chat/completions`。

```bash
read -rsp '输入百炼 API Key ' DASHSCOPE_API_KEY
printf '\n'
export DASHSCOPE_API_KEY
export VLM_BASE_URL='https://ws-5mpqkofajak1094m.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'
export VLM_MODEL='deepseek-v4.1-flash'
```

默认模型为你指定的 `deepseek-v4.1-flash`。百炼官方文档列明该模型在北京地域支持图片输入和 JSON Object 输出。本次简单选物规划使用非思考模式，客户端发送 `enable_thinking=false`。启动脚本已默认设置本业务空间地址和模型名，也支持通过 VLM_BASE_URL、VLM_MODEL 覆盖。请求会发送一张带检测编号的桌面图像、物体列表和用户指令，产生百炼调用费用。

密钥通过隐藏输入读取，进程从环境变量获取。请在自己的设备上配置密钥。

官方配置说明见 [DeepSeek V4.1 Flash 模型文档](https://help.aliyun.com/zh/model-studio/deepseek-v4-1-flash)和 [DeepSeek 调用参考](https://help.aliyun.com/zh/model-studio/deepseek-api)。

## 启动与验证

1. 结束此前运行的 `sort_vision_node.py` 业务进程，确保同一时刻只有一个业务节点。相机按原有流程启动。
2. 在已设置环境变量的终端中启动预览模式。

```bash
cd /root/vision_ws/vision_sorter
bash run_task.sh preview
```

3. 在另一个终端查看任务状态。

```bash
source /opt/tros/humble/setup.bash
ros2 topic echo /task/state
```

4. 在第三个终端提交指令。

```bash
source /opt/tros/humble/setup.bash
ros2 topic pub --once /task/instruction std_msgs/msg/String "{data: '先抓绿色圆柱，再抓绿色球'}"
```

`PREVIEW` 状态中的 `targets` 给出计划顺序、物体属性、检测框和像素位置。预览模式使用模拟串口，适合检查场景与任务计划。`CLARIFY` 表示需要补充指令或调整场景，`UNSUPPORTED` 表示当前动作接口无法满足要求。

5. 确认预览顺序后，结束预览进程，并在原终端启动执行模式。

```bash
bash run_task.sh execute
```

等待现有程序确认 STM32 归零和标定有效，再重新提交指令。执行模式会按照计划驱动设备。每步都等待动作级 `OK`，并使用新画面寻找下一目标。所有目标完成后等待新指令。

## 状态与取消

| 话题 | 内容 |
|---|---|
| `/task/instruction` | `std_msgs/String`，自然语言任务 |
| `/task/cancel` | `std_msgs/Bool`，取消后续步骤 |
| `/task/state` | JSON 任务状态，每两秒发布心跳 |
| `/vision/scene` | JSON 当前全量检测物体和可抓取原因，最高约 5 Hz |
| `/vision/result` | 现有单次目标信息，任务模式附加 `task_id`、`task_step` |
| `/gantry/pos` | 现有 STM32 XY 回传 |

```bash
ros2 topic pub --once /task/cancel std_msgs/msg/Bool '{data: true}'
```

取消后续步骤时，已下发的动作仍由 STM32 完成。紧急停止使用设备自身的急停。任务模式中的 `/sort/reset` 等同取消后续步骤，`/sort/start` 提示通过语言入口提交任务。

任务进行中重复提交指令会返回 `request_rejected`。目标移动超过初始位置 30 像素、出现同类目标身份歧义、持续找不到目标、云端超时或串口异常时会暂停。处理现场问题后重新提交指令。每帧的 `o1` 等编号仅在该帧有效，执行匹配采用初始目标属性和位置。

`DONE_UNVERIFIED` 表示控制步骤结束，其中有步骤只收到普通 `OK`，实际抓取结果待确认。启用固件结果码后，全部步骤均回成功可标成 `DONE_REPORTED`。这两个状态均需后续视觉验证才能确认最终物体位置，不能直接用作人工确认的成功训练标签。

## 当前验证范围和后续工作

离线测试使用真实 JPEG 解码和现有检测后处理、抓取入口，模拟 ROS、模型返回和串口反馈。覆盖计划格式校验、任务顺序、取消后的延迟回复、目标变化、过期场景、队列失败、完成握手、标定拦截及原自动模式。

```bash
# 将补丁文件合并到现有工程后，在 GC/rdk 目录执行
python3 -m unittest discover -s tests -p test_language_tasks.py -v
```

本次尚未使用真实 API Key 调用百炼，也未在 RDK 或 STM32 上运行。仍需完成 API 连通性、现场目标选择准确率和抓放顺序验收。

下一阶段增加带时间戳的任务数据保存与视觉结果验证，随后扩展放置坐标、Z 和夹爪状态协议，再训练 VLA 动作策略。本版提供的任务话题可作为数据采集入口。
