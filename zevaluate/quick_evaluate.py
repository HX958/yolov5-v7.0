# 文件名：quick_evaluate.py - 快速评估工具
import argparse
from ultralytics import YOLO
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser("快速评估推理结果")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--data_dir", type=str, required=True, help="数据集目录")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--device", type=str, default="cpu", help="设备")
    
    args = parser.parse_args()
    
    # 加载模型
    model = YOLO(args.model)
    
    # 运行验证（这会自动计算指标）
    results = model.val(
        data=args.data_dir,
        conf=args.conf,
        device=args.device,
        save_json=True,
        save_txt=True
    )
    
    # 打印结果
    print("\n=== 验证结果 ===")
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall: {results.box.mr:.4f}")
    
    # 按类别显示结果
    if hasattr(results.box, 'maps') and len(results.box.maps) > 0:
        print("\n=== 各类别mAP50 ===")
        for i, map50 in enumerate(results.box.maps):
            class_name = model.names[i] if i < len(model.names) else f"Class_{i}"
            print(f"{class_name}: {map50:.4f}")
    
    print(f"\n详细结果保存在: {results.save_dir}")

if __name__ == "__main__":
    main()
