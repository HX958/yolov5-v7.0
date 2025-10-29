#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JPG图片目录对比工具
比较两个目录中的JPG图片文件，生成差异报告
"""

import os
import argparse
from pathlib import Path


def get_jpg_files(directory):
    """
    获取目录中所有JPG文件的文件名（不含路径）
    
    Args:
        directory (str): 目录路径
        
    Returns:
        set: JPG文件名集合
    """
    jpg_files = set()
    directory_path = Path(directory)
    
    if not directory_path.exists():
        print(f"警告: 目录 {directory} 不存在")
        return jpg_files
    
    # 支持多种JPG扩展名
    jpg_extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG']
    
    for file_path in directory_path.iterdir():
        if file_path.is_file() and file_path.suffix in jpg_extensions:
            jpg_files.add(file_path.name)
    
    return jpg_files


def compare_directories(dir1, dir2, output_dir=None):
    """
    对比两个目录中的JPG文件
    
    Args:
        dir1 (str): 第一个目录路径
        dir2 (str): 第二个目录路径
        output_dir (str): 输出目录，默认为当前目录
    """
    print(f"正在对比目录:")
    print(f"  目录1: {dir1}")
    print(f"  目录2: {dir2}")
    
    # 获取两个目录的JPG文件
    jpg_files_1 = get_jpg_files(dir1)
    jpg_files_2 = get_jpg_files(dir2)
    
    print(f"\n目录1中的JPG文件数量: {len(jpg_files_1)}")
    print(f"目录2中的JPG文件数量: {len(jpg_files_2)}")
    
    # 计算差异
    only_in_dir1 = jpg_files_1 - jpg_files_2  # 只在目录1中的文件
    only_in_dir2 = jpg_files_2 - jpg_files_1  # 只在目录2中的文件
    common_files = jpg_files_1 & jpg_files_2  # 两个目录都有的文件
    
    print(f"两个目录都有的文件数量: {len(common_files)}")
    print(f"只在目录1中的文件数量: {len(only_in_dir1)}")
    print(f"只在目录2中的文件数量: {len(only_in_dir2)}")
    
    # 设置输出目录
    if output_dir is None:
        output_dir = os.getcwd()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 生成差异文件
    if only_in_dir1:
        file1_path = output_path / f"only_in_{Path(dir1).name}.txt"
        with open(file1_path, 'w', encoding='utf-8') as f:
            f.write(f"只在目录 {dir1} 中的JPG文件 (共{len(only_in_dir1)}个):\n")
            f.write("=" * 50 + "\n")
            for filename in sorted(only_in_dir1):
                f.write(f"{filename}\n")
        print(f"\n已生成文件: {file1_path}")
    
    if only_in_dir2:
        file2_path = output_path / f"only_in_{Path(dir2).name}.txt"
        with open(file2_path, 'w', encoding='utf-8') as f:
            f.write(f"只在目录 {dir2} 中的JPG文件 (共{len(only_in_dir2)}个):\n")
            f.write("=" * 50 + "\n")
            for filename in sorted(only_in_dir2):
                f.write(f"{filename}\n")
        print(f"已生成文件: {file2_path}")
    
    # 如果没有差异，生成空文件
    if not only_in_dir1:
        file1_path = output_path / f"only_in_{Path(dir1).name}.txt"
        with open(file1_path, 'w', encoding='utf-8') as f:
            f.write(f"目录 {dir1} 中没有独有的JPG文件\n")
        print(f"\n已生成文件: {file1_path}")
    
    if not only_in_dir2:
        file2_path = output_path / f"only_in_{Path(dir2).name}.txt"
        with open(file2_path, 'w', encoding='utf-8') as f:
            f.write(f"目录 {dir2} 中没有独有的JPG文件\n")
        print(f"已生成文件: {file2_path}")
    
    # 生成公共文件列表（可选）
    if common_files:
        common_file_path = output_path / "common_files.txt"
        with open(common_file_path, 'w', encoding='utf-8') as f:
            f.write(f"两个目录都有的JPG文件 (共{len(common_files)}个):\n")
            f.write("=" * 50 + "\n")
            for filename in sorted(common_files):
                f.write(f"{filename}\n")
        print(f"已生成文件: {common_file_path}")
    
    print(f"\n对比完成！输出文件保存在: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='对比两个目录中的JPG图片文件')
    
    # 设置为可选参数'--dir1'，不加--，会报错error: the following arguments are required: dir1, dir2
    # parser.add_argument('--dir1', default='datasets/hands_label/images', help='第一个目录路径')
    # 保留位置参数，但提供占位默认值，添加 nargs='?' 后，位置参数变为可选
    parser.add_argument('dir1', nargs='?', default='datasets/hands_label/images', help='第一个目录路径')
    parser.add_argument('dir2', nargs='?', default=r'D:\智谷\课件\Program\美甲\hands', help='第二个目录路径')
    parser.add_argument('-o', '--output', default='datasets/hands_label/diff_images', help='输出目录路径（默认为当前目录）')
    
    args = parser.parse_args()
    
    # 检查目录是否存在
    if not os.path.exists(args.dir1):
        print(f"错误: 目录 {args.dir1} 不存在")
        return
    
    if not os.path.exists(args.dir2):
        print(f"错误: 目录 {args.dir2} 不存在")
        return
    
    compare_directories(args.dir1, args.dir2, args.output)


if __name__ == "__main__":
    main()
