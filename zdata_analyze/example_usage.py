#!/usr/bin/env python3
"""
YOLO标签统计分析使用示例
演示如何使用分析工具获取目标位置和尺寸信息
"""

from analyze_bbox_stats import BBoxAnalyzer
from visualize_bbox_stats import BBoxVisualizer
import os


def main():
    """主函数 - 演示分析工具的使用"""
    
    print("="*60)
    print("YOLO标签统计分析工具使用示例")
    print("="*60)
    
    # 设置路径
    labels_dir = "clean_dataset/labels"
    classes_file = "clean_dataset/labels/classes.txt"
    
    # 检查目录是否存在
    if not os.path.exists(labels_dir):
        print(f"错误: 标签目录 '{labels_dir}' 不存在")
        return
    
    print(f"分析目录: {labels_dir}")
    print(f"类别文件: {classes_file}")
    
    # 1. 基本统计分析
    print("\n1. 执行基本统计分析...")
    analyzer = BBoxAnalyzer(labels_dir, classes_file)
    analyzer.analyze_labels()
    analyzer.print_basic_statistics()
    
    # 2. 位置统计分析
    print("\n2. 执行位置统计分析...")
    analyzer.print_position_statistics()
    
    # 3. 尺寸统计分析
    print("\n3. 执行尺寸统计分析...")
    analyzer.print_size_statistics()
    
    # 4. 保存统计结果
    print("\n4. 保存统计结果到JSON文件...")
    analyzer.save_statistics_to_json("detailed_statistics.json")
    
    # 5. 获取详细的统计信息
    print("\n5. 获取详细统计信息...")
    position_stats = analyzer.get_position_statistics()
    size_stats = analyzer.get_size_statistics()
    region_stats = analyzer.get_region_distribution()
    
    # 打印一些关键统计信息
    print("\n关键统计信息摘要:")
    print("-" * 40)
    
    for class_id in position_stats:
        class_name = analyzer.class_names.get(class_id, "未知类别")
        pos_stats = position_stats[class_id]
        size_stats_class = size_stats[class_id]
        
        print(f"\n类别 {class_id} ({class_name}):")
        print(f"  目标数量: {pos_stats['count']}")
        print(f"  平均位置: ({pos_stats['x_center']['mean']:.3f}, {pos_stats['y_center']['mean']:.3f})")
        print(f"  平均尺寸: {size_stats_class['width']['mean']:.3f} x {size_stats_class['height']['mean']:.3f}")
        print(f"  平均面积: {size_stats_class['area']['mean']:.6f}")
        
        # 位置分布特征
        x_std = pos_stats['x_center']['std']
        y_std = pos_stats['y_center']['std']
        if x_std < 0.1 and y_std < 0.1:
            print(f"  位置特征: 集中分布")
        elif x_std > 0.3 or y_std > 0.3:
            print(f"  位置特征: 分散分布")
        else:
            print(f"  位置特征: 中等分散")
        
        # 尺寸特征
        width_std = size_stats_class['width']['std']
        height_std = size_stats_class['height']['std']
        if width_std < 0.01 and height_std < 0.01:
            print(f"  尺寸特征: 尺寸一致")
        elif width_std > 0.05 or height_std > 0.05:
            print(f"  尺寸特征: 尺寸变化大")
        else:
            print(f"  尺寸特征: 尺寸中等变化")
    
    # 6. 区域分布分析
    print("\n6. 区域分布分析...")
    for class_id in region_stats:
        class_name = analyzer.class_names.get(class_id, "未知类别")
        region_data = region_stats[class_id]
        grid_counts = region_data['grid_counts']
        
        # 找到最密集的区域
        max_density_idx = np.unravel_index(np.argmax(grid_counts), grid_counts.shape)
        max_density = np.max(grid_counts)
        
        print(f"\n类别 {class_id} ({class_name}):")
        print(f"  最密集区域: 网格位置 {max_density_idx}, 目标数: {max_density}")
        print(f"  区域分布: 最大密度 {np.max(grid_counts):.1f}, 平均密度 {np.mean(grid_counts):.1f}")
    
    # 7. 生成可视化图表（可选）
    print("\n7. 是否生成可视化图表? (y/n): ", end="")
    try:
        choice = input().lower().strip()
        if choice in ['y', 'yes', '是']:
            print("生成可视化图表...")
            visualizer = BBoxVisualizer(labels_dir, classes_file)
            visualizer.load_data()
            visualizer.plot_all_visualizations("zanalysis_visualizations")
        else:
            print("跳过可视化图表生成")
    except KeyboardInterrupt:
        print("\n跳过可视化图表生成")
    
    print("\n分析完成!")
    print("="*60)


if __name__ == "__main__":
    import numpy as np
    main()
