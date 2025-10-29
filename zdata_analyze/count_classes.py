#!/usr/bin/env python3
"""
标签类别统计工具，统计YOLO格式标签文件中的类别分布情况，
和工具analyze_bbox_stats.py功能重复了，以analyze_bbox_stats.py为准
"""

import os
import glob
from collections import Counter
import argparse


def count_classes_in_labels(labels_dir="datasets/labels", exclude_classes_file=True):
    """
    统计标签文件中的类别分布
    
    Args:
        labels_dir (str): 标签文件目录路径
        exclude_classes_file (bool): 是否排除classes.txt文件
    
    Returns:
        dict: 类别统计结果
    """
    # 获取所有标签文件
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    
    if exclude_classes_file:
        # 排除classes.txt文件
        label_files = [f for f in label_files if not f.endswith("classes.txt")]
    
    print(f"找到 {len(label_files)} 个标签文件")
    
    # 统计类别
    class_counter = Counter()
    total_objects = 0
    empty_files = 0
    
    for label_file in label_files:
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 跳过空文件
            if not lines or (len(lines) == 1 and lines[0].strip() == ''):
                empty_files += 1
                continue
            
            # 处理每一行
            for line in lines:
                line = line.strip()
                if line:  # 非空行
                    parts = line.split()
                    if len(parts) >= 5:  # YOLO格式: class_id x y w h
                        class_id = int(parts[0])
                        class_counter[class_id] += 1
                        total_objects += 1
                        
        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
            continue
    
    return {
        'class_counter': class_counter,
        'total_objects': total_objects,
        'total_files': len(label_files),
        'empty_files': empty_files,
        'non_empty_files': len(label_files) - empty_files
    }


def load_class_names(classes_file="datasets/labels/classes.txt"):
    """
    加载类别名称
    
    Args:
        classes_file (str): 类别名称文件路径
    
    Returns:
        dict: {class_id: class_name} 映射
    """
    class_names = {}
    
    if os.path.exists(classes_file):
        try:
            with open(classes_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        # 处理格式: class_id|class_name
                        if '|' in line:
                            parts = line.split('|')
                            if len(parts) >= 2:
                                class_id = int(parts[0])
                                class_name = parts[1]
                                class_names[class_id] = class_name
                        # 处理格式: class_name (只有名称，按行号作为ID)
                        else:
                            # 如果只是类别名称，按顺序分配ID
                            class_id = len(class_names)
                            class_names[class_id] = line
        except Exception as e:
            print(f"读取类别名称文件时出错: {e}")
    
    return class_names


def print_statistics(stats, class_names=None):
    """
    打印统计结果
    
    Args:
        stats (dict): 统计结果
        class_names (dict): 类别名称映射
    """
    print("\n" + "="*60)
    print("标签类别统计结果")
    print("="*60)
    
    print(f"总标签文件数: {stats['total_files']}")
    print(f"非空标签文件数: {stats['non_empty_files']}")
    print(f"空标签文件数: {stats['empty_files']}")
    print(f"总目标对象数: {stats['total_objects']}")
    
    if stats['class_counter']:
        print(f"\n类别分布:")
        print("-" * 40)
        
        # 按类别ID排序
        for class_id in sorted(stats['class_counter'].keys()):
            count = stats['class_counter'][class_id]
            percentage = (count / stats['total_objects']) * 100 if stats['total_objects'] > 0 else 0
            
            # 获取类别名称
            class_name = "未知类别"
            if class_names and class_id in class_names:
                class_name = class_names[class_id]
            
            print(f"类别 {class_id:2d} ({class_name:>10s}): {count:6d} 个对象 ({percentage:5.1f}%)")
        
        print("-" * 40)
        print(f"总计: {stats['total_objects']:6d} 个对象")
        print(f"类别数: {len(stats['class_counter'])} 个")
    else:
        print("\n未找到任何标签数据")


def main():
    parser = argparse.ArgumentParser(description="统计YOLO标签文件中的类别分布")
    parser.add_argument("--labels_dir", default="datasets/labels", 
                       help="标签文件目录路径 (默认: datasets/labels)")
    parser.add_argument("--classes_file", default="datasets/labels/classes.txt",
                       help="类别名称文件路径 (默认: datasets/labels/classes.txt)")
    parser.add_argument("--include_classes_file", action="store_true",
                       help="包含classes.txt文件在统计中")
    
    args = parser.parse_args()
    
    # 检查标签目录是否存在
    if not os.path.exists(args.labels_dir):
        print(f"错误: 标签目录 '{args.labels_dir}' 不存在")
        return
    
    # 统计类别
    print(f"正在统计目录: {args.labels_dir}")
    stats = count_classes_in_labels(args.labels_dir, not args.include_classes_file)
    
    # 加载类别名称
    class_names = load_class_names(args.classes_file)
    
    # 打印结果
    print_statistics(stats, class_names)


if __name__ == "__main__":
    main()
