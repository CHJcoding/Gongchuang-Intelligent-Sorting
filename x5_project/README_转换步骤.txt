模型转 bin（RDK X5 / bayes-e）——本目录已备好，虚拟机里照着跑
==========================================================

【已经替你做完的】
  onnx/best.onnx           45MB 已确认是 BPU 需要的 6 输出布局，与本板现有 bin 完全一致：
                           out0 (1,80,80,8) cls   out1 (1,80,80,64) box
                           out2 (1,40,40,8) cls   out3 (1,40,40,64) box
                           out4 (1,20,20,8) cls   out5 (1,20,20,64) box
                           输入 (1,3,640,640) float RGB NCHW，scale 1/255。
                           (对照：板端 gc_best_1029.bin 就是这套形状，所以不用再改 head.py、不用重新导出)
  config/convert.yaml      已按你的流程文档写好，march=bayes-e
  calib_data/images_1/     120 张校准图（100 张有料 + 20 张空盘负样本，480x640 原始尺寸）
  output/                  空目录，转换产物会落这里

【虚拟机里要做的】
1) 把整个 x5_project 目录拷进 Ubuntu 虚拟机，比如放到 ~/Desktop/x5_project
   （容器内 /workspace 映射这个目录，所以路径必须与 convert.yaml 里一致）

2) 拉镜像并打标准名：
   docker pull docker.1panel.live/openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
   docker tag docker.1panel.live/openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8

3) 起容器（注意镜像 tag 就用上面这个，不加 -py310 后缀，和你上次成功那次保持一致）：
   docker run -it --name x5_dev -v ~/Desktop/x5_project:/workspace -w /workspace openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
   （如果 x5_dev 已存在：docker rm x5_dev 后再起；或 docker start -ai x5_dev）

4) 容器里先体检（可选，几十秒）：
   hb_mapper checker --model-type onnx --march bayes-e --model /workspace/onnx/best.onnx

5) 转换：
   hb_mapper makertbin --model-type onnx --config /workspace/config/convert.yaml
   日志末尾出现 'Convert success' 或 'End hb_mapper' 即成功。
   产物在 output/ 下：yolov8_best_bin（是目录形式还是文件形式取决于工具链版本），
   404 报错多为 2026 年新版本 ultralytics 的导出算子，如果真报错把完整日志发我。

6) exit 退出容器，然后看宿主机 ~/Desktop/x5_project/output/ 里的 yolov8_best_bin。
   （如果你在虚拟机里是 root，路径是 /root/Desktop/x5_project/output/）

7) 传回开发板（板子 IP 192.168.1.108）：
   scp ~/Desktop/x5_project/output/yolov8_best_bin root@192.168.1.108:/root/vision_ws/gc_best_1031.bin
   传完告诉我，我改 config.py:17 YOLO_BIN_MODEL 指向它并重启业务节点、跑一遍现场验证。

【注意事项】
  - 转换工具链版本最好和板端 hbrt 3.15.54 对齐（上次旧 bin 是 3.15.55 编的，能跑但会打印一行版本不一致警告，不影响结果）。
  - convert.yaml 里 calibration 的 cal_data_dir 写的是 /workspace/calib_data/images_1（不是 images），别改。
  - 若虚拟机磁盘紧张：这个目录里最大的就是 onnx(45MB) + 校准图(13MB)，容器镜像另算（约 5~8GB）。

【如果是 Linux 虚拟机命令行】压缩包在同级 x5_project.zip，解压后目录结构不变。