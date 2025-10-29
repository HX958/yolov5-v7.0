#!/usr/bin/env python3
"""
将空标签样本对应的图片和标签移动到新目录
该脚本会检查标签文件，如果标签文件为空（或只包含空白字符），
则将对应的图片文件和标签文件从原目录中移动到指定的输出目录。
"""

import os
import glob
import shutil
from pathlib import Path
import argparse


def remove_empty_label_images(images_dir="datasets/images", labels_dir="datasets/labels", output_dir="datasets/empty_images"):
    """
    将空标签对应的图片文件和标签文件移动到新目录
    
    Args:
        images_dir (str): 图片文件目录路径
        labels_dir (str): 标签文件目录路径
        output_dir (str): 输出目录路径
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建标签输出子目录
    labels_output_dir = os.path.join(output_dir, "labels")
    os.makedirs(labels_output_dir, exist_ok=True)
    
    # 获取所有标签文件
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    
    # 排除classes.txt文件
    label_files = [f for f in label_files if not f.endswith("classes.txt")]
    
    print(f"找到 {len(label_files)} 个标签文件")
    
    moved_count = 0
    
    for label_file in label_files:
        try:
            # 检查标签文件是否为空
            with open(label_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # 如果标签文件为空，则移动对应的图片文件和标签文件
            if not content:
                # 获取对应的图片文件名
                label_name = os.path.basename(label_file)
                image_name = os.path.splitext(label_name)[0] + ".jpg"
                image_file = os.path.join(images_dir, image_name)
                
                # 检查图片文件是否存在
                if os.path.exists(image_file):
                    # 移动图片文件到输出目录
                    destination = os.path.join(output_dir, image_name)
                    shutil.move(image_file, destination)
                    print(f"已移动空标签对应的图片: {image_name} -> {output_dir}")
                    
                    # 移动标签文件到标签输出子目录
                    label_destination = os.path.join(labels_output_dir, label_name)
                    shutil.move(label_file, label_destination)
                    print(f"已移动空标签文件: {label_name} -> {labels_output_dir}")
                    
                    moved_count += 1
                else:
                    # 检查是否有其他格式的图片文件
                    found_image = False
                    for ext in ['.png', '.jpeg', '.bmp', '.tiff']:
                        alt_image_name = os.path.splitext(label_name)[0] + ext
                        alt_image_file = os.path.join(images_dir, alt_image_name)
                        if os.path.exists(alt_image_file):
                            # 移动图片文件到输出目录
                            destination = os.path.join(output_dir, alt_image_name)
                            shutil.move(alt_image_file, destination)
                            print(f"已移动空标签对应的图片: {alt_image_name} -> {output_dir}")
                            
                            # 移动标签文件到标签输出子目录
                            label_destination = os.path.join(labels_output_dir, label_name)
                            shutil.move(label_file, label_destination)
                            print(f"已移动空标签文件: {label_name} -> {labels_output_dir}")
                            
                            moved_count += 1
                            found_image = True
                            break
                    
                    if not found_image:
                        # 即使没有找到图片文件，也移动标签文件
                        label_destination = os.path.join(labels_output_dir, label_name)
                        shutil.move(label_file, label_destination)
                        print(f"标签文件为空但未找到对应图片，已移动标签: {label_name} -> {labels_output_dir}")
                        moved_count += 1
                    
        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
            continue
    
    print(f"\n总共移动了 {moved_count} 个空标签文件及相关图片到 {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="将空标签样本对应的图片和标签移动到新目录")
    parser.add_argument("--images_dir", default="datasets/images", 
                       help="图片文件目录路径 (默认: datasets/images)")
    parser.add_argument("--labels_dir", default="datasets/labels",
                       help="标签文件目录路径 (默认: datasets/labels)")
    parser.add_argument("--output_dir", default="datasets/empty_images",
                       help="输出目录路径 (默认: datasets/empty_images)")
    
    args = parser.parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.images_dir):
        print(f"错误: 图片目录 '{args.images_dir}' 不存在")
        return
    
    if not os.path.exists(args.labels_dir):
        print(f"错误: 标签目录 '{args.labels_dir}' 不存在")
        return
    
    # 确认操作
    print(f"图片目录: {args.images_dir}")
    print(f"标签目录: {args.labels_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"标签输出子目录: {os.path.join(args.output_dir, 'labels')}")
    confirm = input("确认要移动空标签对应的图片和标签文件吗? (y/N): ")
    
    if confirm.lower() in ['y', 'yes']:
        remove_empty_label_images(args.images_dir, args.labels_dir, args.output_dir)
    else:
        print("操作已取消")


if __name__ == "__main__":
    main()