#!/usr/bin/env python3
"""
数据集颜色直方图统计分析工具
支持统计全图和标注框内区域的颜色分布
"""

import os
import glob
import cv2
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


class ColorHistogramAnalyzer:
    """颜色直方图分析器"""
    
    def __init__(self, images_dir, labels_dir=None, classes_file=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.classes_file = classes_file
        self.class_names = self._load_class_names()
        
        # 统计结果存储
        self.stats = {
            'total_images': 0,
            'processed_images': 0,
            'histogram_data': defaultdict(list),  # 按类别存储直方图数据
            'full_image_histograms': [],  # 全图直方图
            'bbox_histograms': defaultdict(list),  # 标注框内直方图
            'color_channels': ['B', 'G', 'R'],  # OpenCV使用BGR格式
            'histogram_bins': 256
        }
    
    def _load_class_names(self):
        """加载类别名称"""
        class_names = {}
        if self.classes_file and os.path.exists(self.classes_file):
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
                            else:
                                # 简单格式：每行一个类别名称
                                class_id = len(class_names)
                                class_names[class_id] = line
            except Exception as e:
                print(f"读取类别名称文件时出错: {e}")
        return class_names
    
    def analyze_color_histograms(self, analyze_bbox_only=False, analyze_full_only=False):
        """
        分析颜色直方图
        
        Args:
            analyze_bbox_only: 只分析标注框内区域
            analyze_full_only: 只分析全图
        """
        # 获取所有图像文件
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(self.images_dir, ext)))
        
        self.stats['total_images'] = len(image_files)
        print(f"找到 {len(image_files)} 个图像文件")
        
        if len(image_files) == 0:
            print("错误：没有找到任何图像文件")
            return
        
        # 处理每个图像
        for i, image_path in enumerate(image_files):
            if (i + 1) % 100 == 0:
                print(f"已处理 {i + 1}/{len(image_files)} 个图像")
            
            try:
                # 读取图像
                image = cv2.imread(image_path)
                if image is None:
                    print(f"警告：无法读取图像 {image_path}")
                    continue
                
                # 分析全图直方图
                if not analyze_bbox_only:
                    full_hist = self._calculate_histogram(image)
                    self.stats['full_image_histograms'].append(full_hist)
                
                # 分析标注框内直方图
                if not analyze_full_only and self.labels_dir:
                    bbox_hists = self._analyze_bbox_histograms(image, image_path)
                    for class_id, hist in bbox_hists.items():
                        self.stats['bbox_histograms'][class_id].append(hist)
                
                self.stats['processed_images'] += 1
                
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")
                continue
        
        print(f"成功处理 {self.stats['processed_images']} 个图像")
    
    def _calculate_histogram(self, image):
        """计算图像的颜色直方图"""
        hist = {}
        for i, channel in enumerate(self.stats['color_channels']):
            hist[channel] = cv2.calcHist([image], [i], None, [256], [0, 256]).flatten()
        return hist
    
    def _analyze_bbox_histograms(self, image, image_path):
        """分析标注框内的颜色直方图"""
        bbox_hists = {}
        
        # 获取对应的标签文件
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        label_path = os.path.join(self.labels_dir, base_name + ".txt")
        
        if not os.path.exists(label_path):
            return bbox_hists
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            height, width = image.shape[:2]
            
            for line in lines:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        bbox_width = float(parts[3])
                        bbox_height = float(parts[4])
                        
                        # 转换为像素坐标
                        x1 = int((x_center - bbox_width / 2) * width)
                        y1 = int((y_center - bbox_height / 2) * height)
                        x2 = int((x_center + bbox_width / 2) * width)
                        y2 = int((y_center + bbox_height / 2) * height)
                        
                        # 确保坐标在图像范围内
                        x1 = max(0, min(x1, width - 1))
                        y1 = max(0, min(y1, height - 1))
                        x2 = max(0, min(x2, width - 1))
                        y2 = max(0, min(y2, height - 1))
                        
                        # 提取标注框区域
                        bbox_region = image[y1:y2, x1:x2]
                        
                        if bbox_region.size > 0:
                            # 计算标注框内的直方图
                            hist = self._calculate_histogram(bbox_region)
                            bbox_hists[class_id] = hist
                        
        except Exception as e:
            print(f"处理标签文件 {label_path} 时出错: {e}")
        
        return bbox_hists
    
    def get_histogram_statistics(self):
        """获取直方图统计信息"""
        stats = {}
        
        # 全图直方图统计
        if self.stats['full_image_histograms']:
            full_stats = self._calculate_histogram_stats(self.stats['full_image_histograms'])
            stats['full_image'] = full_stats
        
        # 标注框内直方图统计
        if self.stats['bbox_histograms']:
            bbox_stats = {}
            for class_id, histograms in self.stats['bbox_histograms'].items():
                if histograms:
                    class_stats = self._calculate_histogram_stats(histograms)
                    class_name = self.class_names.get(class_id, f"类别{class_id}")
                    bbox_stats[class_id] = {
                        'class_name': class_name,
                        'count': len(histograms),
                        'statistics': class_stats
                    }
            stats['bbox_regions'] = bbox_stats
        
        return stats
    
    def _calculate_histogram_stats(self, histograms):
        """计算直方图统计信息"""
        if not histograms:
            return {}
        
        stats = {}
        
        for channel in self.stats['color_channels']:
            # 收集该通道的所有直方图数据
            channel_data = []
            for hist in histograms:
                channel_data.append(hist[channel])
            
            # 转换为numpy数组
            channel_data = np.array(channel_data)
            
            # 计算统计信息，将numpy数组转换为Python列表以便JSON序列化
            channel_stats = {
                'mean_histogram': np.mean(channel_data, axis=0).tolist(),
                'std_histogram': np.std(channel_data, axis=0).tolist(),
                'min_histogram': np.min(channel_data, axis=0).tolist(),
                'max_histogram': np.max(channel_data, axis=0).tolist(),
                'total_pixels': np.sum(channel_data, axis=1).tolist(),
                'mean_intensity': float(np.mean([np.sum(hist[channel]) for hist in histograms])),
                'std_intensity': float(np.std([np.sum(hist[channel]) for hist in histograms]))
            }
            
            stats[channel] = channel_stats
        
        return stats
    
    def visualize_histograms(self, output_dir="color_histogram_results"):
        """可视化直方图结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 全图直方图可视化
        if self.stats['full_image_histograms']:
            self._plot_full_image_histograms(output_dir)
        
        # 标注框内直方图可视化
        if self.stats['bbox_histograms']:
            self._plot_bbox_histograms(output_dir)
        
        # 对比图
        if self.stats['full_image_histograms'] and self.stats['bbox_histograms']:
            self._plot_comparison_histograms(output_dir)
    
    def _plot_full_image_histograms(self, output_dir):
        """绘制全图直方图"""
        if not self.stats['full_image_histograms']:
            return
        
        # 计算平均直方图
        avg_hist = {}
        for channel in self.stats['color_channels']:
            channel_data = [hist[channel] for hist in self.stats['full_image_histograms']]
            avg_hist[channel] = np.mean(channel_data, axis=0)
        
        # 绘制直方图
        plt.figure(figsize=(12, 8))
        colors = ['blue', 'green', 'red']
        
        for i, (channel, color) in enumerate(zip(self.stats['color_channels'], colors)):
            plt.subplot(2, 2, i + 1)
            plt.plot(avg_hist[channel], color=color, linewidth=2)
            plt.title(f'{channel} Channel Average Histogram (Full Image)')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
        
        # 合并显示
        plt.subplot(2, 2, 4)
        for channel, color in zip(self.stats['color_channels'], colors):
            plt.plot(avg_hist[channel], color=color, linewidth=2, label=f'{channel} Channel')
        plt.title('Full Image Color Histogram Comparison')
        plt.xlabel('Pixel Value')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'full_image_histograms.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_bbox_histograms(self, output_dir):
        """绘制标注框内直方图"""
        if not self.stats['bbox_histograms']:
            return
        
        colors = ['blue', 'green', 'red']
        
        for class_id, histograms in self.stats['bbox_histograms'].items():
            if not histograms:
                continue
            
            class_name = self.class_names.get(class_id, f"类别{class_id}")
            
            # 计算平均直方图
            avg_hist = {}
            for channel in self.stats['color_channels']:
                channel_data = [hist[channel] for hist in histograms]
                avg_hist[channel] = np.mean(channel_data, axis=0)
            
            # 绘制直方图
            plt.figure(figsize=(12, 8))
            
            for i, (channel, color) in enumerate(zip(self.stats['color_channels'], colors)):
                plt.subplot(2, 2, i + 1)
                plt.plot(avg_hist[channel], color=color, linewidth=2)
                plt.title(f'{channel} Channel Average Histogram ({class_name})')
                plt.xlabel('Pixel Value')
                plt.ylabel('Frequency')
                plt.grid(True, alpha=0.3)
            
            # 合并显示
            plt.subplot(2, 2, 4)
            for channel, color in zip(self.stats['color_channels'], colors):
                plt.plot(avg_hist[channel], color=color, linewidth=2, label=f'{channel} Channel')
            plt.title(f'{class_name} BBox Color Histogram Comparison')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'bbox_histogram_class_{class_id}_{class_name}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_comparison_histograms(self, output_dir):
        """绘制全图与标注框内直方图对比"""
        if not self.stats['full_image_histograms'] or not self.stats['bbox_histograms']:
            return
        
        # 计算全图平均直方图
        full_avg = {}
        for channel in self.stats['color_channels']:
            channel_data = [hist[channel] for hist in self.stats['full_image_histograms']]
            full_avg[channel] = np.mean(channel_data, axis=0)
        
        colors = ['blue', 'green', 'red']
        
        for class_id, histograms in self.stats['bbox_histograms'].items():
            if not histograms:
                continue
            
            class_name = self.class_names.get(class_id, f"类别{class_id}")
            
            # 计算标注框内平均直方图
            bbox_avg = {}
            for channel in self.stats['color_channels']:
                channel_data = [hist[channel] for hist in histograms]
                bbox_avg[channel] = np.mean(channel_data, axis=0)
            
            # 绘制对比图
            plt.figure(figsize=(15, 10))
            
            for i, (channel, color) in enumerate(zip(self.stats['color_channels'], colors)):
                plt.subplot(2, 3, i + 1)
                plt.plot(full_avg[channel], color=color, linewidth=2, label='Full Image', alpha=0.7)
                plt.plot(bbox_avg[channel], color=color, linewidth=2, label=f'{class_name} BBox', linestyle='--')
                plt.title(f'{channel} Channel Comparison')
                plt.xlabel('Pixel Value')
                plt.ylabel('Frequency')
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            # 合并对比
            plt.subplot(2, 3, 4)
            for channel, color in zip(self.stats['color_channels'], colors):
                plt.plot(full_avg[channel], color=color, linewidth=2, label=f'Full-{channel}', alpha=0.7)
            plt.title('Full Image Color Histogram')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(2, 3, 5)
            for channel, color in zip(self.stats['color_channels'], colors):
                plt.plot(bbox_avg[channel], color=color, linewidth=2, label=f'{class_name}-{channel}', linestyle='--')
            plt.title(f'{class_name} BBox Color Histogram')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 差异图
            plt.subplot(2, 3, 6)
            for channel, color in zip(self.stats['color_channels'], colors):
                diff = bbox_avg[channel] - full_avg[channel]
                plt.plot(diff, color=color, linewidth=2, label=f'{channel} Diff')
            plt.title(f'{class_name} BBox vs Full Image Difference')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency Difference')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'comparison_histogram_class_{class_id}_{class_name}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def save_statistics_to_json(self, output_file="color_histogram_statistics.json"):
        """保存统计结果到JSON文件"""
        stats_data = {
            'basic_info': {
                'total_images': self.stats['total_images'],
                'processed_images': self.stats['processed_images'],
                'class_names': self.class_names
            },
            'histogram_statistics': self.get_histogram_statistics()
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n统计结果已保存到: {output_file}")
    
    def print_statistics(self):
        """打印统计信息"""
        print("\n" + "="*80)
        print("颜色直方图统计分析结果")
        print("="*80)
        
        print(f"总图像数: {self.stats['total_images']}")
        print(f"成功处理图像数: {self.stats['processed_images']}")
        
        if self.stats['full_image_histograms']:
            print(f"\n全图直方图统计:")
            print(f"  分析图像数: {len(self.stats['full_image_histograms'])}")
        
        if self.stats['bbox_histograms']:
            print(f"\n标注框内直方图统计:")
            for class_id, histograms in self.stats['bbox_histograms'].items():
                class_name = self.class_names.get(class_id, f"类别{class_id}")
                print(f"  类别 {class_id} ({class_name}): {len(histograms)} 个标注框")


def main():
    parser = argparse.ArgumentParser(description="数据集颜色直方图统计分析工具")
    parser.add_argument("--images_dir", default="/root/autodl-tmp/falldetect/fall_dataset/test/images", help="图像文件目录路径")
    parser.add_argument("--labels_dir", default="/root/autodl-tmp/falldetect/fall_dataset/test/labels", help="标签文件目录路径（可选）")
    parser.add_argument("--classes_file", help="类别名称文件路径（可选）")
    parser.add_argument("--output_dir", default="/root/autodl-tmp/falldetect/yolov5/datasets", 
                       help="输出目录路径 (默认: color_histogram_results)")
    parser.add_argument("--output_json", default="/root/autodl-tmp/falldetect/yolov5/datasets/color_histogram_statistics_test.json",
                       help="输出JSON文件路径 (默认: color_histogram_statistics.json)")
    parser.add_argument("--bbox_only", default=True, 
                       help="只分析标注框内区域（需要提供labels_dir）")
    parser.add_argument("--full_only", default=False, 
                       help="只分析全图")
    parser.add_argument("--no_visualization", action="store_true", 
                       help="不生成可视化图表")
    
    args = parser.parse_args()
    
    # 检查图像目录是否存在
    if not os.path.exists(args.images_dir):
        print(f"错误: 图像目录 '{args.images_dir}' 不存在")
        return
    
    # 检查标签目录（如果指定了bbox_only）
    if args.bbox_only and not args.labels_dir:
        print("错误: 使用 --bbox_only 时必须提供 --labels_dir")
        return
    
    if args.labels_dir and not os.path.exists(args.labels_dir):
        print(f"错误: 标签目录 '{args.labels_dir}' 不存在")
        return
    
    # 创建分析器
    analyzer = ColorHistogramAnalyzer(args.images_dir, args.labels_dir, args.classes_file)
    
    # 分析颜色直方图
    print("开始分析颜色直方图...")
    analyzer.analyze_color_histograms(args.bbox_only, args.full_only)
    
    # 打印统计信息
    analyzer.print_statistics()
    
    # 生成可视化图表
    if not args.no_visualization:
        print("生成可视化图表...")
        analyzer.visualize_histograms(args.output_dir)
        print(f"可视化结果已保存到: {args.output_dir}")
    
    # 保存统计结果
    analyzer.save_statistics_to_json(args.output_json)


if __name__ == "__main__":
    main()
