#!/usr/bin/env python3
"""
YOLO标签目标位置和尺寸可视化工具,生成热力图、分布图等可视化图表
位置热力图、散点图；尺寸分布图；类别对比图
"""
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import argparse
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class BBoxVisualizer:
    """边界框可视化器"""
    
    def __init__(self, labels_dir="datasets/labels", classes_file="datasets/labels/classes.txt"):
        self.labels_dir = labels_dir
        self.classes_file = classes_file
        self.class_names = self._load_class_names()
        self.bbox_data = defaultdict(list)
        self.position_data = defaultdict(list)
        self.size_data = defaultdict(list)
        
    def _load_class_names(self):
        """加载类别名称"""
        class_names = {}
        if os.path.exists(self.classes_file):
            try:
                with open(self.classes_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split('|')
                            if len(parts) >= 2:
                                class_id = int(parts[0])
                                class_name = parts[1]
                                class_names[class_id] = class_name
            except Exception as e:
                print(f"读取类别名称文件时出错: {e}")
        return class_names
    
    def load_data(self):
        """加载标签数据"""
        label_files = glob.glob(os.path.join(self.labels_dir, "*.txt"))
        label_files = [f for f in label_files if not f.endswith("classes.txt")]
        
        print(f"加载 {len(label_files)} 个标签文件的数据...")
        
        for label_file in label_files:
            self._load_single_file(label_file)
        
        # 转换为numpy数组
        for class_id in self.bbox_data:
            self.bbox_data[class_id] = np.array(self.bbox_data[class_id])
            self.position_data[class_id] = np.array(self.position_data[class_id])
            self.size_data[class_id] = np.array(self.size_data[class_id])
        
        print(f"数据加载完成，共 {len(self.bbox_data)} 个类别")
    
    def _load_single_file(self, label_file):
        """加载单个标签文件"""
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines or (len(lines) == 1 and lines[0].strip() == ''):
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
                        
                        self.bbox_data[class_id].append([x_center, y_center, width, height])
                        self.position_data[class_id].append([x_center, y_center])
                        self.size_data[class_id].append([width, height, width * height])
                        
        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
    
    def plot_position_heatmap(self, grid_size=20, save_path=None):
        """绘制位置热力图"""
        if not self.position_data:
            print("没有位置数据可绘制")
            return
        
        # 计算子图布局
        n_classes = len(self.position_data)
        if n_classes == 0:
            return
        
        cols = min(3, n_classes)
        rows = (n_classes + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        
        # 确保axes始终是二维数组
        if n_classes == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        for idx, (class_id, positions) in enumerate(self.position_data.items()):
            if len(positions) == 0:
                continue
                
            row = idx // cols
            col = idx % cols
            ax = axes[row, col]
            
            # 创建热力图数据
            heatmap_data = np.zeros((grid_size, grid_size))
            x_centers = positions[:, 0]
            y_centers = positions[:, 1]
            
            # 将坐标转换为网格索引
            x_grid = np.floor(x_centers * grid_size).astype(int)
            y_grid = np.floor(y_centers * grid_size).astype(int)
            
            # 确保索引在有效范围内
            x_grid = np.clip(x_grid, 0, grid_size - 1)
            y_grid = np.clip(y_grid, 0, grid_size - 1)
            
            # 统计每个网格中的目标数量
            for x, y in zip(x_grid, y_grid):
                heatmap_data[y, x] += 1
            
            # 绘制热力图
            im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='equal')
            ax.set_title(f'类别 {class_id} ({self.class_names.get(class_id, "未知")})\n'
                        f'目标数: {len(positions)}', fontsize=10)
            ax.set_xlabel('X位置')
            ax.set_ylabel('Y位置')
            
            # 添加颜色条
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # 隐藏多余的子图
        for idx in range(n_classes, rows * cols):
            row = idx // cols
            col = idx % cols
            if rows > 1:
                axes[row, col].set_visible(False)
            else:
                axes[col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"位置热力图已保存到: {save_path}")
        
        plt.show()
    
    def plot_position_scatter(self, save_path=None):
        """绘制位置散点图"""
        if not self.position_data:
            print("没有位置数据可绘制")
            return
        
        n_classes = len(self.position_data)
        if n_classes == 0:
            return
        
        cols = min(3, n_classes)
        rows = (n_classes + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        
        # 确保axes始终是二维数组
        if n_classes == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
        
        for idx, (class_id, positions) in enumerate(self.position_data.items()):
            if len(positions) == 0:
                continue
                
            row = idx // cols
            col = idx % cols
            ax = axes[row, col]
            
            x_centers = positions[:, 0]
            y_centers = positions[:, 1]
            
            # 绘制散点图
            ax.scatter(x_centers, y_centers, alpha=0.6, s=20, color=colors[idx])
            ax.set_title(f'类别 {class_id} ({self.class_names.get(class_id, "未知")})\n'
                        f'目标数: {len(positions)}', fontsize=10)
            ax.set_xlabel('X中心位置')
            ax.set_ylabel('Y中心位置')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
        
        # 隐藏多余的子图
        for idx in range(n_classes, rows * cols):
            row = idx // cols
            col = idx % cols
            if rows > 1:
                axes[row, col].set_visible(False)
            else:
                axes[col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"位置散点图已保存到: {save_path}")
        
        plt.show()
    
    def plot_size_distribution(self, save_path=None):
        """绘制尺寸分布图"""
        if not self.size_data:
            print("没有尺寸数据可绘制")
            return
        
        n_classes = len(self.size_data)
        if n_classes == 0:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 准备数据
        all_widths = []
        all_heights = []
        all_areas = []
        class_labels = []
        
        for class_id, sizes in self.size_data.items():
            if len(sizes) == 0:
                continue
            widths = sizes[:, 0]
            heights = sizes[:, 1]
            areas = sizes[:, 2]
            
            all_widths.extend(widths)
            all_heights.extend(heights)
            all_areas.extend(areas)
            class_labels.extend([f'类别{class_id}({self.class_names.get(class_id, "未知")})'] * len(widths))
        
        # 宽度分布
        axes[0, 0].hist(all_widths, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('宽度分布')
        axes[0, 0].set_xlabel('宽度')
        axes[0, 0].set_ylabel('频次')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 高度分布
        axes[0, 1].hist(all_heights, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('高度分布')
        axes[0, 1].set_xlabel('高度')
        axes[0, 1].set_ylabel('频次')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 面积分布
        axes[1, 0].hist(all_areas, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('面积分布')
        axes[1, 0].set_xlabel('面积')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 宽高比分布
        width_height_ratios = [w/h for w, h in zip(all_widths, all_heights) if h > 0]
        axes[1, 1].hist(width_height_ratios, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('宽高比分布')
        axes[1, 1].set_xlabel('宽高比 (宽度/高度)')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"尺寸分布图已保存到: {save_path}")
        
        plt.show()
    
    def plot_class_comparison(self, save_path=None):
        """绘制类别对比图"""
        if not self.size_data:
            print("没有数据可绘制")
            return
        
        # 准备数据
        class_ids = []
        mean_widths = []
        mean_heights = []
        mean_areas = []
        counts = []
        
        for class_id, sizes in self.size_data.items():
            if len(sizes) == 0:
                continue
            class_ids.append(class_id)
            mean_widths.append(np.mean(sizes[:, 0]))
            mean_heights.append(np.mean(sizes[:, 1]))
            mean_areas.append(np.mean(sizes[:, 2]))
            counts.append(len(sizes))
        
        if not class_ids:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 平均宽度对比
        bars1 = axes[0, 0].bar(range(len(class_ids)), mean_widths, alpha=0.7)
        axes[0, 0].set_title('各类别平均宽度对比')
        axes[0, 0].set_xlabel('类别')
        axes[0, 0].set_ylabel('平均宽度')
        axes[0, 0].set_xticks(range(len(class_ids)))
        axes[0, 0].set_xticklabels([f'类别{id}' for id in class_ids])
        axes[0, 0].grid(True, alpha=0.3)
        
        # 平均高度对比
        bars2 = axes[0, 1].bar(range(len(class_ids)), mean_heights, alpha=0.7)
        axes[0, 1].set_title('各类别平均高度对比')
        axes[0, 1].set_xlabel('类别')
        axes[0, 1].set_ylabel('平均高度')
        axes[0, 1].set_xticks(range(len(class_ids)))
        axes[0, 1].set_xticklabels([f'类别{id}' for id in class_ids])
        axes[0, 1].grid(True, alpha=0.3)
        
        # 平均面积对比
        bars3 = axes[1, 0].bar(range(len(class_ids)), mean_areas, alpha=0.7)
        axes[1, 0].set_title('各类别平均面积对比')
        axes[1, 0].set_xlabel('类别')
        axes[1, 0].set_ylabel('平均面积')
        axes[1, 0].set_xticks(range(len(class_ids)))
        axes[1, 0].set_xticklabels([f'类别{id}' for id in class_ids])
        axes[1, 0].grid(True, alpha=0.3)
        
        # 目标数量对比
        bars4 = axes[1, 1].bar(range(len(class_ids)), counts, alpha=0.7)
        axes[1, 1].set_title('各类别目标数量对比')
        axes[1, 1].set_xlabel('类别')
        axes[1, 1].set_ylabel('目标数量')
        axes[1, 1].set_xticks(range(len(class_ids)))
        axes[1, 1].set_xticklabels([f'类别{id}' for id in class_ids])
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"类别对比图已保存到: {save_path}")
        
        plt.show()
    
    def plot_all_visualizations(self, output_dir="visualization_outputs"):
        """生成所有可视化图表"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        print("生成位置热力图...")
        self.plot_position_heatmap(save_path=os.path.join(output_dir, "position_heatmap.png"))
        
        print("生成位置散点图...")
        self.plot_position_scatter(save_path=os.path.join(output_dir, "position_scatter.png"))
        
        print("生成尺寸分布图...")
        self.plot_size_distribution(save_path=os.path.join(output_dir, "size_distribution.png"))
        
        print("生成类别对比图...")
        self.plot_class_comparison(save_path=os.path.join(output_dir, "class_comparison.png"))
        
        print(f"所有可视化图表已保存到目录: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="YOLO标签目标位置和尺寸可视化工具")
    parser.add_argument("--labels_dir", default="datasets/labels", 
                       help="标签文件目录路径 (默认: datasets/labels)")
    parser.add_argument("--classes_file", default="datasets/labels/classes.txt",
                       help="类别名称文件路径 (默认: datasets/labels/classes.txt)")
    parser.add_argument("--output_dir", default="visualization_outputs",
                       help="输出目录路径 (默认: visualization_outputs)")
    parser.add_argument("--heatmap", action="store_true",
                       help="生成位置热力图")
    parser.add_argument("--scatter", action="store_true",
                       help="生成位置散点图")
    parser.add_argument("--size_dist", action="store_true",
                       help="生成尺寸分布图")
    parser.add_argument("--comparison", action="store_true",
                       help="生成类别对比图")
    parser.add_argument("--all", action="store_true",
                       help="生成所有可视化图表")
    
    args = parser.parse_args()
    
    # 检查标签目录是否存在
    if not os.path.exists(args.labels_dir):
        print(f"错误: 标签目录 '{args.labels_dir}' 不存在")
        return
    
    # 创建可视化器并加载数据
    visualizer = BBoxVisualizer(args.labels_dir, args.classes_file)
    visualizer.load_data()
    
    if not visualizer.position_data and not visualizer.size_data:
        print("没有找到有效的标签数据")
        return
    
    # 根据参数生成图表
    if args.all:
        visualizer.plot_all_visualizations(args.output_dir)
    else:
        if args.heatmap:
            visualizer.plot_position_heatmap()
        if args.scatter:
            visualizer.plot_position_scatter()
        if args.size_dist:
            visualizer.plot_size_distribution()
        if args.comparison:
            visualizer.plot_class_comparison()
        
        # 如果没有指定任何选项，默认显示所有图表
        if not any([args.heatmap, args.scatter, args.size_dist, args.comparison]):
            visualizer.plot_all_visualizations(args.output_dir)


if __name__ == "__main__":
    main()
