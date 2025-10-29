#!/usr/bin/env python3
"""
YOLO标签面积分布分析工具
分析每个类别标签的面积分布情况，将面积按大小分组统计，便于发现极小或极大目标
因为YOLO标签中的坐标都是归一化到[0,1]范围内的，所以面积也是相对值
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

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'FangSong', 'KaiTi']
plt.rcParams['axes.unicode_minus'] = False


class AreaDistributionAnalyzer:
    """面积分布分析器"""
    
    def __init__(self, labels_dir="datasets/labels", classes_file="datasets/labels/classes.txt"):
        self.labels_dir = labels_dir
        self.classes_file = classes_file
        self.class_names = self._load_class_names()
        self.area_data = defaultdict(list)  # 按类别存储面积数据
        self.total_objects = 0
        self.class_counter = Counter()
        
    def _load_class_names(self):
        """加载类别名称"""
        class_names = {}
        if os.path.exists(self.classes_file):
            try:
                with open(self.classes_file, 'r', encoding='utf-8') as f:
                    lines = [line.strip() for line in f.readlines()]
                    for i, line in enumerate(lines):
                        if line:
                            class_names[i] = line
            except Exception as e:
                print(f"读取类别名称文件时出错: {e}")
        return class_names
    
    def analyze_labels(self):
        """分析所有标签文件的面积分布"""
        label_files = glob.glob(os.path.join(self.labels_dir, "*.txt"))
        label_files = [f for f in label_files if not f.endswith("classes.txt")]
        
        print(f"找到 {len(label_files)} 个标签文件")
        
        for label_file in label_files:
            self._analyze_single_file(label_file)
        
        print(f"总共分析了 {self.total_objects} 个对象")
    
    def _analyze_single_file(self, label_file):
        """分析单个标签文件"""
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            for line in lines:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # 计算面积 (相对面积)
                        area = width * height
                        
                        # 存储面积数据
                        self.area_data[class_id].append(area)
                        self.class_counter[class_id] += 1
                        self.total_objects += 1
                        
        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
    
    def print_area_distribution(self, bins=10):
        """打印面积分布统计信息"""
        print("\n" + "="*80)
        print("YOLO标签面积分布统计")
        print("="*80)
        
        # 定义面积分组区间（可根据实际情况调整）
        area_ranges = [
            (0, 0.001, "极小目标 (<0.1%)"),
            (0.001, 0.005, "超小目标 (0.1%-0.5%)"),
            (0.005, 0.01, "很小目标 (0.5%-1%)"),
            (0.01, 0.02, "小目标 (1%-2%)"),
            (0.02, 0.05, "中等偏小目标 (2%-5%)"),
            (0.05, 0.1, "中等目标 (5%-10%)"),
            (0.1, 0.2, "中等偏大目标 (10%-20%)"),
            (0.2, 0.5, "大目标 (20%-50%)"),
            (0.5, 1.0, "超大目标 (50%-100%)"),
            (1.0, float('inf'), "极大目标 (>100%)")
        ]
        
        total_area_stats = {
            'tiny': 0,      # < 0.1%
            'small': 0,     # 0.1% - 1%
            'medium': 0,    # 1% - 10%
            'large': 0,     # 10% - 50%
            'huge': 0       # > 50%
        }
        
        for class_id in sorted(self.area_data.keys()):
            areas = np.array(self.area_data[class_id])
            class_name = self.class_names.get(class_id, f"类别 {class_id}")
            
            print(f"\n类别 {class_id}: {class_name} (共 {len(areas)} 个对象)")
            print("-" * 60)
            
            # 按面积区间统计
            class_range_counts = defaultdict(int)
            for area in areas:
                for min_area, max_area, range_name in area_ranges:
                    if min_area <= area < max_area:
                        class_range_counts[range_name] += 1
                        # 统计到总体分类中
                        if area < 0.001:
                            total_area_stats['tiny'] += 1
                        elif area < 0.01:
                            total_area_stats['small'] += 1
                        elif area < 0.1:
                            total_area_stats['medium'] += 1
                        elif area < 0.5:
                            total_area_stats['large'] += 1
                        else:
                            total_area_stats['huge'] += 1
                        break
            
            # 打印各区间统计
            for min_area, max_area, range_name in area_ranges:
                count = class_range_counts[range_name]
                if count > 0:
                    percentage = (count / len(areas)) * 100
                    print(f"  {range_name:25s}: {count:6d} 个 ({percentage:5.1f}%)")
            
            # 打印统计数据
            print(f"\n  面积统计:")
            print(f"    最小面积: {np.min(areas):.6f}")
            print(f"    最大面积: {np.max(areas):.6f}")
            print(f"    平均面积: {np.mean(areas):.6f}")
            print(f"    面积中位数: {np.median(areas):.6f}")
            print(f"    面积标准差: {np.std(areas):.6f}")
        
        # 打印总体统计
        print("\n" + "="*80)
        print("总体面积分布统计")
        print("="*80)
        print(f"{'面积范围':25s} | {'数量':>8s} | {'百分比':>8s}")
        print("-" * 50)
        total_objects = sum(total_area_stats.values())
        if total_objects > 0:
            print(f"{'极小目标 (<0.1%)':25s} | {total_area_stats['tiny']:8d} | {(total_area_stats['tiny']/total_objects*100):7.2f}%")
            print(f"{'小目标 (0.1%-1%)':25s} | {total_area_stats['small']:8d} | {(total_area_stats['small']/total_objects*100):7.2f}%")
            print(f"{'中等目标 (1%-10%)':25s} | {total_area_stats['medium']:8d} | {(total_area_stats['medium']/total_objects*100):7.2f}%")
            print(f"{'大目标 (10%-50%)':25s} | {total_area_stats['large']:8d} | {(total_area_stats['large']/total_objects*100):7.2f}%")
            print(f"{'极大目标 (>50%)':25s} | {total_area_stats['huge']:8d} | {(total_area_stats['huge']/total_objects*100):7.2f}%")
            print("-" * 50)
            print(f"{'总计':25s} | {total_objects:8d} | {100.00:7.2f}%")
    
    def plot_area_distribution(self, output_dir="area_distribution_plots"):
        """绘制面积分布图"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 为每个类别绘制面积分布直方图
        for class_id in sorted(self.area_data.keys()):
            areas = np.array(self.area_data[class_id])
            class_name = self.class_names.get(class_id, f"类别 {class_id}")
            
            plt.figure(figsize=(10, 6))
            plt.hist(areas, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            plt.xlabel('面积 (相对值)')
            plt.ylabel('数量')
            plt.title(f'{class_name} 面积分布直方图')
            plt.grid(True, alpha=0.3)
            
            # 保存图像
            filename = f"{class_id}_{class_name.replace('/', '_')}_area_distribution.png"
            filepath = os.path.join(output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"已保存 {class_name} 的面积分布图: {filepath}")
        
        # 绘制所有类别的面积箱线图
        if len(self.area_data) > 1:
            plt.figure(figsize=(12, 8))
            all_areas = []
            labels = []
            
            for class_id in sorted(self.area_data.keys()):
                areas = np.array(self.area_data[class_id])
                class_name = self.class_names.get(class_id, f"类别 {class_id}")
                all_areas.append(areas)
                labels.append(class_name)
            
            # 修复弃用的API：将labels改为tick_labels
            plt.boxplot(all_areas, tick_labels=labels)
            plt.ylabel('面积 (相对值)')
            plt.title('各类别面积分布箱线图')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
            
            filepath = os.path.join(output_dir, "all_classes_area_boxplot.png")
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"已保存所有类别的面积箱线图: {filepath}")
    
    def save_area_statistics(self, output_file="area_statistics.json"):
        """保存面积统计结果到JSON文件，按面积分组保存而不是保存所有面积值"""
        stats_data = {
            'total_objects': self.total_objects,
            'class_names': self.class_names,
            'class_counter': dict(self.class_counter),
            'area_statistics': {}
        }
        
        # 定义面积分组区间
        area_ranges = [
            (0, 0.001, "极小目标 (<0.1%)"),
            (0.001, 0.005, "超小目标 (0.1%-0.5%)"),
            (0.005, 0.01, "很小目标 (0.5%-1%)"),
            (0.01, 0.02, "小目标 (1%-2%)"),
            (0.02, 0.05, "中等偏小目标 (2%-5%)"),
            (0.05, 0.1, "中等目标 (5%-10%)"),
            (0.1, 0.2, "中等偏大目标 (10%-20%)"),
            (0.2, 0.5, "大目标 (20%-50%)"),
            (0.5, 1.0, "超大目标 (50%-100%)"),
            (1.0, float('inf'), "极大目标 (>100%)")
        ]
        
        # 为每个类别计算面积统计信息
        for class_id in sorted(self.area_data.keys()):
            areas = np.array(self.area_data[class_id])
            class_name = self.class_names.get(class_id, f"类别 {class_id}")
            
            # 按面积区间统计数量
            range_counts = {}
            for min_area, max_area, range_name in area_ranges:
                count = np.sum((areas >= min_area) & (areas < max_area))
                range_counts[range_name] = int(count)
            
            stats_data['area_statistics'][class_id] = {
                'class_name': class_name,
                'count': len(areas),
                'area_min': float(np.min(areas)),
                'area_max': float(np.max(areas)),
                'area_mean': float(np.mean(areas)),
                'area_median': float(np.median(areas)),
                'area_std': float(np.std(areas)),
                'area_distribution': range_counts  # 按分组保存数量而不是所有面积值
            }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n面积统计结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="YOLO标签面积分布分析工具")
    parser.add_argument("--labels_dir", default="datasets/labels", 
                       help="标签文件目录路径 (默认: datasets/labels)")
    parser.add_argument("--classes_file", default="datasets/labels/classes.txt",
                       help="类别名称文件路径 (默认: datasets/labels/classes.txt)")
    parser.add_argument("--output_json", default="area_statistics.json",
                       help="输出JSON文件路径 (默认: area_statistics.json)")
    parser.add_argument("--plot", action="store_true",default=True,
                       help="生成面积分布图")
    parser.add_argument("--plot_dir", default="zarea_distribution_plots",
                       help="面积分布图保存目录 (默认: area_distribution_plots)")
    
    args = parser.parse_args()
    
    # 检查标签目录是否存在
    if not os.path.exists(args.labels_dir):
        print(f"错误: 标签目录 '{args.labels_dir}' 不存在")
        return
    
    # 创建分析器并分析
    analyzer = AreaDistributionAnalyzer(args.labels_dir, args.classes_file)
    analyzer.analyze_labels()
    
    # 打印面积分布统计
    analyzer.print_area_distribution()
    
    # 生成分布图
    if args.plot:
        analyzer.plot_area_distribution(args.plot_dir)
    
    # 保存统计结果
    analyzer.save_area_statistics(args.output_json)


if __name__ == "__main__":
    main()