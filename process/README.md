# process/ —— 排查过程与一次性中间产物

这里的东西**不是产品的一部分**，只是当时排查问题的留存：探针脚本、诊断图、现场截图。
留着的唯一理由是「以后遇到同类问题能照着再查一遍」。**整目录可以随时删掉，不影响运行。**

## 目录

| 子目录 | 内容 | 怎么来的 |
|---|---|---|
| `probes/` | 8 个推理链路探针：`probe_input_layout`（要什么输入布局）、`probe_output_diff`（输出是否随输入变）、`probe_outs`（6 个输出的形状与统计）、`probe_scores`（训练图上为什么分数低）、`probe_sens` / `probe_top`（cls 峰值与 DFL 距离判据）、`probe_preproc` / `probe_old`（预处理与旧模型 A/B） | 2026-10-29 查「模型输出与输入无关」，最终定位到 `pyeasy_dnn` 四维 nv12 输入被静默忽略 |
| `diag_tools/` | 12 个板端一次性脚本：`bin3way`（三种 bin 对比）、`cap_frames`、`chan_offline`、`color_eval`、`diag_stat`、`eval_other`、`fp32_live`、`hsv_probe`、`mask_stat`、`mask_vis`、`sep_offline`、`sep_stat` | 10-31 同一轮排查，用来在板上核对通道顺序、掩膜与 HSV 统计 |
| `scan/` | 现场截图与标注对比图：`board_marked_1031.png` + `board_corners_1031.csv`（54 角点与 4 个 STEP）、`tight_box_demo*.jpg`（框贴合对比）、`labeled*.jpg`（物料编号照片）、`annotate_style*.jpg` | 各次现场核对留下的证据图 |

## 使用建议

- 要重现某次排查：先看子目录里的脚本注释，顶部的 docstring 通常写了「为什么需要它」和判据。
- 这些脚本大多写死了当时的板端路径（`/root/vision_ws/...`）与文件名，**不能直接当通用工具用**；
  成熟了的逻辑都上移到 `tools/` 或 `test/` 了。
- `process/scan/` 已在 `.gitignore` 里（图片不入库），其余 `.py` 入库只作留档。
- 清理：`rm -rf process/` 就行，没有任何依赖。