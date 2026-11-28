第二次转换：修 int8 量化掉点（2026-10-31 23:2x）
=================================================

为什么再转一次
--------------
上一版 bin（gc_best_1032b.bin）能跑，但 int8 量化把置信度打下来了：

  现场 1126 会话帧，逐帧 top-1 类别（8 类 + 空盘）
  ----------------------------------------------------------
  类别        fp32 模型        上一版 int8 bin
  BQ          0.9x             0.76   (15/15 正确)
  CUBE        0.9x             0.69   (15/15 正确)
  WLZ         0.9x             0.79   (15/15 正确)
  SMT         0.9x             0.62   (15/15 正确)
  SLZ         0.9x             0.66   (13/15)
  YZHU        0.9x             0.62   (15/15 正确)
  LK          0.87 (50/50)     0.11   (4/15)   ← 掉得最狠，基本检不到
  空盘误检    —                0/15          ← 这一项反而变好了

fp32 模型对同一批 LK 帧是 50/50 全中、均值 0.87，所以不是模型不会，是量化。

这次改了两处
------------
1) cls 分支的 sigmoid 烧进图里（onnx/best_sig.onnx）
   输出恒在 0~1，量化刻度不再被极端 logit 拉偏。
   板端解码器用「有负数或 >1 就当 logits」自动判别，认得这种图。
2) 校准集换成 calib_data/images_2（140 张）
   在原来 images_1（100 有料 + 20 空盘）基础上加了 20 张现场 LK 帧，
   让量化校准也看到 LK 的数值范围。

操作（在虚拟机里）
------------------
  1. 解压覆盖：把 x5_project 整个覆盖到 ~/Desktop/x5_project
     （config/convert.yaml 已改好，不用手改）
  2. docker exec -it x5_dev bash        # 或重新 docker run，见下
  3. 进容器后：
       cd /workspace
       hb_mapper checker --model-type onnx --march bayes-e --model /workspace/onnx/best_sig.onnx
       hb_mapper makertbin --model-type onnx --config /workspace/config/convert.yaml
  4. 产物：/workspace/output/yolov8_lk.bin
  5. 传回板端：
       scp output/yolov8_lk.bin root@192.168.1.113:/root/vision_ws/gc_1032b_v2.bin

换了新文件名（yolov8_lk），产物不会和上一版撞名，方便对比。

我这边收到 bin 后会做同样的逐类统计（fp32 / v1 / v2 三方对比），
确认 LK 回到 0.8+ 且空盘仍然 0 误检，再决定是否正式换上。
