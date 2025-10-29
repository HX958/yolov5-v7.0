#!/usr/bin/env python3
"""
YOLO标签目标位置和尺寸统计分析工具
分析标签文件中目标的位置分布、尺寸分布等统计信息
和工具count_classes.py功能重复了，此文件可以将统计信息写入一个json文件，count_classes.py没有
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path


class BBoxAnalyzer:
    """边界框分析器"""
    
    def __init__(self, labels_dir="datasets/labels", classes_file="datasets/labels/classes.txt"):
        self.labels_dir = labels_dir
        self.classes_file = classes_file
        self.class_names = self._load_class_names()
        self.stats = {
            'class_counter': Counter(),
            'total_objects': 0,
            'total_files': 0,
            'empty_files': 0,
            'bbox_data': defaultdict(list),  # 按类别存储边界框数据
            'position_data': defaultdict(list),  # 按类别存储位置数据
            'size_data': defaultdict(list),  # 按类别存储尺寸数据
        }
    
    def _load_class_names(self):
        """加载类别名称"""
        class_names = {}
        if os.path.exists(self.classes_file):
            try:
                with open(self.classes_file, 'r', encoding='utf-8') as f:
                    for class_id, line in enumerate(f):
                        line = line.strip()
                        if line:
                            class_names[class_id] = line
            except Exception as e:
                print(f"读取类别名称文件时出错: {e}")
        return class_names
    
    def analyze_labels(self):
        """分析所有标签文件"""
        label_files = glob.glob(os.path.join(self.labels_dir, "*.txt"))
        label_files = [f for f in label_files if not f.endswith("classes.txt")]
        
        self.stats['total_files'] = len(label_files)
        print(f"找到 {len(label_files)} 个标签文件")
        
        for label_file in label_files:
            self._analyze_single_file(label_file)
        
        # 转换为numpy数组便于分析
        for class_id in self.stats['bbox_data']:
            self.stats['bbox_data'][class_id] = np.array(self.stats['bbox_data'][class_id])
            self.stats['position_data'][class_id] = np.array(self.stats['position_data'][class_id])
            self.stats['size_data'][class_id] = np.array(self.stats['size_data'][class_id])
    
    def _analyze_single_file(self, label_file):
        """分析单个标签文件"""
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines or (len(lines) == 1 and lines[0].strip() == ''):
                self.stats['empty_files'] += 1
                return
            
            for line in lines:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # 统计信息
                        self.stats['class_counter'][class_id] += 1
                        self.stats['total_objects'] += 1
                        
                        # 存储边界框数据 [x_center, y_center, width, height]
                        self.stats['bbox_data'][class_id].append([x_center, y_center, width, height])
                        
                        # 存储位置数据 [x_center, y_center]
                        self.stats['position_data'][class_id].append([x_center, y_center])
                        
                        # 存储尺寸数据 [width, height, area]
                        area = width * height
                        self.stats['size_data'][class_id].append([width, height, area])
                        
        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
    
    def get_position_statistics(self):
        """获取位置统计信息"""
        position_stats = {}
        
        for class_id in self.stats['position_data']:
            if len(self.stats['position_data'][class_id]) == 0:
                continue
                
            positions = self.stats['position_data'][class_id]
            x_centers = positions[:, 0]
            y_centers = positions[:, 1]
            
            position_stats[class_id] = {
                'count': len(positions),
                'x_center': {
                    'mean': np.mean(x_centers),
                    'std': np.std(x_centers),
                    'min': np.min(x_centers),
                    'max': np.max(x_centers),
                    'median': np.median(x_centers)
                },
                'y_center': {
                    'mean': np.mean(y_centers),
                    'std': np.std(y_centers),
                    'min': np.min(y_centers),
                    'max': np.max(y_centers),
                    'median': np.median(y_centers)
                }
            }
        
        return position_stats
    
    def get_size_statistics(self):
        """获取尺寸统计信息"""
        size_stats = {}
        
        for class_id in self.stats['size_data']:
            if len(self.stats['size_data'][class_id]) == 0:
                continue
                
            sizes = self.stats['size_data'][class_id]
            widths = sizes[:, 0]
            heights = sizes[:, 1]
            areas = sizes[:, 2]
            
            size_stats[class_id] = {
                'count': len(sizes),
                'width': {
                    'mean': np.mean(widths),
                    'std': np.std(widths),
                    'min': np.min(widths),
                    'max': np.max(widths),
                    'median': np.median(widths)
                },
                'height': {
                    'mean': np.mean(heights),
                    'std': np.std(heights),
                    'min': np.min(heights),
                    'max': np.max(heights),
                    'median': np.median(heights)
                },
                'area': {
                    'mean': np.mean(areas),
                    'std': np.std(areas),
                    'min': np.min(areas),
                    'max': np.max(areas),
                    'median': np.median(areas)
                }
            }
        
        return size_stats
    
    def get_region_distribution(self, grid_size=10):
        """获取区域分布统计（将图像分为grid_size x grid_size的网格）"""
        region_stats = {}
        
        for class_id in self.stats['position_data']:
            if len(self.stats['position_data'][class_id]) == 0:
                continue
                
            positions = self.stats['position_data'][class_id]
            x_centers = positions[:, 0]
            y_centers = positions[:, 1]
            
            # 将坐标转换为网格索引
            x_grid = np.floor(x_centers * grid_size).astype(int)
            y_grid = np.floor(y_centers * grid_size).astype(int)
            
            # 确保索引在有效范围内
            x_grid = np.clip(x_grid, 0, grid_size - 1)
            y_grid = np.clip(y_grid, 0, grid_size - 1)
            
            # 统计每个网格中的目标数量
            grid_counts = np.zeros((grid_size, grid_size))
            for x, y in zip(x_grid, y_grid):
                grid_counts[y, x] += 1
            
            region_stats[class_id] = {
                'grid_counts': grid_counts,
                'total_in_grid': np.sum(grid_counts),
                'max_in_cell': np.max(grid_counts),
                'density': grid_counts / np.sum(grid_counts) if np.sum(grid_counts) > 0 else grid_counts
            }
        
        return region_stats
    
    def print_basic_statistics(self):
        """打印基本统计信息"""
        print("\n" + "="*80)
        print("YOLO标签统计分析结果")
        print("="*80)
        
        print(f"总标签文件数: {self.stats['total_files']}")
        print(f"非空标签文件数: {self.stats['total_files'] - self.stats['empty_files']}")
        print(f"空标签文件数: {self.stats['empty_files']}")
        print(f"总目标对象数: {self.stats['total_objects']}")
        
        if self.stats['class_counter']:
            print(f"\n类别分布:")
            print("-" * 60)
            
            for class_id in sorted(self.stats['class_counter'].keys()):
                count = self.stats['class_counter'][class_id]
                percentage = (count / self.stats['total_objects']) * 100 if self.stats['total_objects'] > 0 else 0
                
                class_name = self.class_names.get(class_id, "未知类别")
                print(f"类别 {class_id:2d} ({class_name:>10s}): {count:6d} 个对象 ({percentage:5.1f}%)")
            
            print("-" * 60)
            print(f"总计: {self.stats['total_objects']:6d} 个对象")
            print(f"类别数: {len(self.stats['class_counter'])} 个")
    
    def print_position_statistics(self):
        """打印位置统计信息"""
        position_stats = self.get_position_statistics()
        
        print(f"\n位置统计信息:")
        print("="*80)
        
        for class_id in sorted(position_stats.keys()):
            stats = position_stats[class_id]
            class_name = self.class_names.get(class_id, "未知类别")
            
            print(f"\n类别 {class_id} ({class_name}):")
            print(f"  目标数量: {stats['count']}")
            print(f"  X中心位置: 均值={stats['x_center']['mean']:.4f}, "
                  f"标准差={stats['x_center']['std']:.4f}, "
                  f"范围=[{stats['x_center']['min']:.4f}, {stats['x_center']['max']:.4f}]")
            print(f"  Y中心位置: 均值={stats['y_center']['mean']:.4f}, "
                  f"标准差={stats['y_center']['std']:.4f}, "
                  f"范围=[{stats['y_center']['min']:.4f}, {stats['y_center']['max']:.4f}]")
    
    def print_size_statistics(self):
        """打印尺寸统计信息"""
        size_stats = self.get_size_statistics()
        
        print(f"\n尺寸统计信息:")
        print("="*80)
        
        for class_id in sorted(size_stats.keys()):
            stats = size_stats[class_id]
            class_name = self.class_names.get(class_id, "未知类别")
            
            print(f"\n类别 {class_id} ({class_name}):")
            print(f"  目标数量: {stats['count']}")
            print(f"  宽度: 均值={stats['width']['mean']:.4f}, "
                  f"标准差={stats['width']['std']:.4f}, "
                  f"范围=[{stats['width']['min']:.4f}, {stats['width']['max']:.4f}]")
            print(f"  高度: 均值={stats['height']['mean']:.4f}, "
                  f"标准差={stats['height']['std']:.4f}, "
                  f"范围=[{stats['height']['min']:.4f}, {stats['height']['max']:.4f}]")
            print(f"  面积: 均值={stats['area']['mean']:.6f}, "
                  f"标准差={stats['area']['std']:.6f}, "
                  f"范围=[{stats['area']['min']:.6f}, {stats['area']['max']:.6f}]")
    
    def save_statistics_to_json(self, output_file="bbox_statistics.json"):
        """保存统计结果到JSON文件"""
        stats_data = {
            'basic_stats': {
                'total_files': self.stats['total_files'],
                'empty_files': self.stats['empty_files'],
                'not_empty_files':self.stats['total_files'] - self.stats['empty_files'],
                'total_objects': self.stats['total_objects'],
                'class_distribution': dict(self.stats['class_counter'])
            },
            'class_names': self.class_names,
            'position_statistics': self.get_position_statistics(),
            'size_statistics': self.get_size_statistics()
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n统计结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="YOLO标签目标位置和尺寸统计分析工具")
    parser.add_argument("--labels_dir", default="datasets/hands_label/labels", 
                       help="标签文件目录路径")
    parser.add_argument("--classes_file", default="datasets/hands_label/labels/classes.txt",
                       help="类别名称文件路径 ")
    parser.add_argument("--output_json", default="bbox_statistics.json",
                       help="输出JSON文件路径")
    parser.add_argument("--show_position", action="store_true",
                       help="显示位置统计信息")
    parser.add_argument("--show_size", action="store_true",
                       help="显示尺寸统计信息")
    parser.add_argument("--show_all", action="store_true",
                       help="显示所有统计信息")
    
    args = parser.parse_args()
    
    # 检查标签目录是否存在
    if not os.path.exists(args.labels_dir):
        print(f"错误: 标签目录 '{args.labels_dir}' 不存在")
        return
    
    # 创建分析器并分析
    analyzer = BBoxAnalyzer(args.labels_dir, args.classes_file)
    analyzer.analyze_labels()
    
    # 打印基本统计信息
    analyzer.print_basic_statistics()
    
    # 根据参数显示其他统计信息
    if args.show_all or args.show_position:
        analyzer.print_position_statistics()
    
    if args.show_all or args.show_size:
        analyzer.print_size_statistics()
    
    # 保存统计结果
    analyzer.save_statistics_to_json(args.output_json)


if __name__ == "__main__":
    main()
