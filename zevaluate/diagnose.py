# 诊断脚本
import os
from ultralytics import YOLO
from pathlib import Path
import numpy as np

def diagnose_model():
    # 1. 检查模型是否能正常加载
    model_path = "runs/defect/defect_yolo/weights/last.pt"
    print(f"检查模型: {model_path}")
    
    try:
        model = YOLO(model_path)
        print("✓ 模型加载成功")
        print(f"模型类别: {model.names}")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return
    
    # 2. 检查数据集
    data_dir = "clean_dataset/edge2/sliced/train"
    images_dir = Path(data_dir) / "images"
    labels_dir = Path(data_dir) / "labels"
    
    print(f"\n检查数据集:")
    print(f"图片目录: {images_dir}")
    print(f"标签目录: {labels_dir}")
    
    # 获取几张图片进行测试
    image_files = list(images_dir.glob("*.jpg"))[:5]
    print(f"找到 {len(image_files)} 张测试图片")
    
    # 3. 测试不同置信度阈值
    print(f"\n测试不同置信度阈值:")
    for conf in [0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
        print(f"\n置信度阈值: {conf}")
        try:
            results = model.predict(
                source=str(images_dir),
                conf=conf,
                device="0",
                save=False,
                verbose=False
            )
            
            total_detections = 0
            for result in results:
                if result.boxes is not None:
                    total_detections += len(result.boxes)
            
            print(f"  检测到 {total_detections} 个目标")
            
            if total_detections > 0:
                print(f"  ✓ 在置信度 {conf} 下检测到目标")
                break
        except Exception as e:
            print(f"  ✗ 推理失败: {e}")
    
    # 4. 检查标签文件
    print(f"\n检查标签文件:")
    label_files = list(labels_dir.glob("*.txt"))[:3]
    for label_file in label_files:
        print(f"标签文件: {label_file.name}")
        with open(label_file, 'r') as f:
            lines = f.readlines()
            print(f"  标签数量: {len(lines)}")
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    print(f"    类别: {class_id}, 坐标: {parts[1:5]}")

if __name__ == "__main__":
    diagnose_model()