# 调试评估工具
import os
from pathlib import Path
from ultralytics import YOLO
import numpy as np

def debug_evaluation():
    # 加载模型
    model = YOLO("runs/defect/defect_yolo/weights/last.pt")
    
    # 测试几张图片
    data_dir = Path("clean_dataset/edge2/sliced/train")
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"
    
    # 获取前5张图片
    image_files = list(images_dir.glob("*.jpg"))[:5]
    
    print("=== 调试评估工具 ===")
    
    for img_path in image_files:
        img_name = img_path.stem
        label_path = labels_dir / f"{img_name}.txt"
        
        print(f"\n图片: {img_name}")
        
        # 1. 检查标签文件
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
                print(f"  标签数量: {len(lines)}")
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x, y, w, h = map(float, parts[1:5])
                        print(f"    类别: {class_id}, 坐标: ({x:.3f}, {y:.3f}, {w:.3f}, {h:.3f})")
        else:
            print("  无标签文件")
        
        # 2. 运行推理
        results = model.predict(
            source=str(img_path),
            conf=0.25,
            device="0",
            save=False,
            verbose=False
        )
        
        result = results[0]
        if result.boxes is not None and len(result.boxes) > 0:
            print(f"  检测数量: {len(result.boxes)}")
            for i, box in enumerate(result.boxes):
                class_id = int(box.cls.cpu().numpy()[0])
                conf = float(box.conf.cpu().numpy()[0])
                x, y, w, h = box.xywh.cpu().numpy()[0]
                print(f"    检测{i}: 类别={class_id}, 置信度={conf:.3f}, 坐标=({x:.3f}, {y:.3f}, {w:.3f}, {h:.3f})")
        else:
            print("  无检测结果")
        
        # 3. 检查坐标范围
        if label_path.exists():
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        x, y, w, h = map(float, parts[1:5])
                        print(f"  标签坐标范围: x∈[0,1], y∈[0,1], w∈[0,1], h∈[0,1]")
                        break

if __name__ == "__main__":
    debug_evaluation()