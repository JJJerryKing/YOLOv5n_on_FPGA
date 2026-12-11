YOLOv5n 单图片 TCP 推理客户端
1.infer_tcp:一次推理，调用yolo_input和decode
2.decode.py:YOLO检测后处理程序
    1.1.把PL输出的原始Detect数据转换为检测框、类别和置信度。
3.yolo_input:按照格式打包原图

4.运行产物
  4.1.输入datasets/evaluation/images下的图片
  4.2.输出
    4.2.1.input.bin、input.png、input.json：输入数据、输入可视化及预处理信息
    4.2.2.fine.bin、medium.bin、coarse.bin：PL 原始输出
    4.2.3.run.json：运行信息和耗时
    4.2.4.detections.json、detections.png：检测结果及画框图片