#!/usr/bin/env python3
"""
整合背景数据到主数据集
将无标签的背景图片整合到训练数据中
"""

import os
import shutil
from pathlib import Path

def integrate_background_data():
    """
    将背景数据整合到主数据集
    """
    # 路径设置
    main_images_dir = Path("datasets/hands_label/images")
    main_labels_dir = Path("datasets/hands_label/labels")
    background_images_dir = Path("datasets/hands_label/separated_data/empty_data/images")
    background_labels_dir = Path("datasets/hands_label/separated_data/empty_data/labels")
    
    # 检查目录存在
    if not background_images_dir.exists():
        print(f"背景图片目录不存在: {background_images_dir}")
        return
    
    if not main_images_dir.exists():
        print(f"主图片目录不存在: {main_images_dir}")
        return
    
    # 创建背景标签目录（如果不存在）
    background_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计信息
    copied_images = 0
    created_labels = 0
    
    print("开始整合背景数据...")
    
    # 遍历背景图片
    for img_file in background_images_dir.glob("*.jpg"):
        # 复制图片到主数据集
        target_img = main_images_dir / img_file.name
        if not target_img.exists():
            shutil.copy2(img_file, target_img)
            copied_images += 1
        
        # 创建对应的空标签文件
        label_file = img_file.stem + ".txt"
        target_label = main_labels_dir / label_file
        
        if not target_label.exists():
            # 创建空标签文件
            target_label.write_text("", encoding='utf-8')
            created_labels += 1
    
    print(f"整合完成!")
    print(f"复制图片: {copied_images} 张")
    print(f"创建空标签: {created_labels} 个")
    print(f"主数据集现在包含: {len(list(main_images_dir.glob('*.jpg')))} 张图片")

if __name__ == "__main__":
    integrate_background_data()
