#!/usr/bin/env python3
"""
自动划分数据集为训练集、验证集和测试集
使用YOLOv5的autosplit功能
"""

import sys
from pathlib import Path

# 添加YOLOv5路径
ROOT = Path(__file__).parent.parent  # 回到项目根目录
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from utils.dataloaders import autosplit

def main():
    """
    自动划分数据集
    """
    # 数据集路径
    images_path = Path("datasets/hands_label/images")
    
    if not images_path.exists():
        print(f"错误: 图片目录不存在 {images_path}")
        return
    
    print("开始自动划分数据集...")
    print(f"图片目录: {images_path}")
    
    # 使用autosplit函数
    # weights=(0.9, 0.1, 0.0) 表示 90%训练, 10%验证, 0%测试
    # annotated_only=True 表示只使用有标注的图片
    autosplit(path=images_path, weights=(0.9, 0.1, 0.0), annotated_only=True)
    
    print("\n数据集划分完成!")
    print("生成的文件:")
    print("  - datasets/hands_label/autosplit_train.txt")
    print("  - datasets/hands_label/autosplit_val.txt") 
    print("  - datasets/hands_label/autosplit_test.txt")
    
    # 显示划分结果
    train_file = Path("datasets/hands_label/autosplit_train.txt")
    val_file = Path("datasets/hands_label/autosplit_val.txt")
    
    if train_file.exists():
        train_count = len(train_file.read_text().strip().split('\n'))
        print(f"\n训练集: {train_count} 张图片")
    
    if val_file.exists():
        val_count = len(val_file.read_text().strip().split('\n'))
        print(f"验证集: {val_count} 张图片")

if __name__ == "__main__":
    main()
