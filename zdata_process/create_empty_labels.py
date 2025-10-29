#!/usr/bin/env python3
"""
为无标签图片创建对应的空标签文件
新增功能：检查有标签但没有对应图片的文件，并打印文件名
Python版本实现
"""

import os
from pathlib import Path

def create_empty_labels():
    """
    为每个无标签图片创建对应的空标签文件
    """
    # 路径设置
    images_dir = Path("datasets/hands_label/images")
    labels_dir = Path("datasets/hands_label/labels")
    
    # 检查目录存在
    if not images_dir.exists():
        print(f"图片目录不存在: {images_dir}")
        return
    
    # 创建标签目录（如果不存在）
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计信息
    created_count = 0
    existing_count = 0
    orphan_labels = []  # 存储有标签但没有对应图片的文件
    
    print("开始创建空标签文件...")
    
    # 遍历所有jpg图片
    for img_file in images_dir.glob("*.jpg"):
        # 获取文件名（不含扩展名）
        basename = img_file.stem
        
        # 对应的标签文件路径
        label_file = labels_dir / f"{basename}.txt"
        
        if not label_file.exists():
            # 创建空标签文件
            label_file.write_text("", encoding='utf-8')
            created_count += 1
            print(f"创建: {label_file}")
        else:
            existing_count += 1
    
    # 检查有标签但没有对应图片的文件
    print("\n检查有标签但没有对应图片的文件...")
    for label_file in labels_dir.glob("*.txt"):
        basename = label_file.stem
        img_file = images_dir / f"{basename}.jpg"
        
        if not img_file.exists():
            orphan_labels.append(label_file.name)
    
    print(f"\n完成!")
    print(f"新创建的空标签文件: {created_count} 个")
    print(f"已存在的标签文件: {existing_count} 个")
    print(f"总图片数量: {len(list(images_dir.glob('*.jpg')))} 张")
    
    # 打印有标签但没有对应图片的文件
    if orphan_labels:
        print(f"\n有标签但没有对应图片的文件 ({len(orphan_labels)} 个):")
        for label_name in orphan_labels:
            print(f"  - {label_name}")
    else:
        print("\n所有标签文件都有对应的图片文件")

if __name__ == "__main__":
    create_empty_labels()
