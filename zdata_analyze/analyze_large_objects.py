"""
计算每个类别的边界框平均面积
找出包含至少一个超过该类别平均面积的目标框的图片
将这些图片的名称（包括扩展名）写入 large_objects_images.txt 文件
"""
import os
import numpy as np
from collections import defaultdict

def analyze_bbox_stats(label_dir):
    """
    分析边界框统计数据
    
    Args:
        label_dir (str): 标签文件目录路径
        
    Returns:
        dict: 包含各类别统计信息的字典
    """
    class_stats = defaultdict(lambda: {
        'areas': [],
        'count': 0,
        'avg_area': 0,
        'min_area': float('inf'),
        'max_area': 0
    })
    
    # 遍历所有标签文件
    for filename in os.listdir(label_dir):
        if not filename.endswith('.txt') or filename == 'classes.txt':
            continue
            
        file_path = os.path.join(label_dir, filename)
        
        # 读取标签文件
        with open(file_path, 'r') as f:
            lines = f.readlines()
            
        # 处理每个边界框
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            class_id = int(parts[0])
            width = float(parts[3])
            height = float(parts[4])
            area = width * height
            
            class_stats[class_id]['areas'].append(area)
            class_stats[class_id]['count'] += 1
            class_stats[class_id]['min_area'] = min(class_stats[class_id]['min_area'], area)
            class_stats[class_id]['max_area'] = max(class_stats[class_id]['max_area'], area)
    
    # 计算平均面积
    for class_id in class_stats:
        if class_stats[class_id]['areas']:
            class_stats[class_id]['avg_area'] = np.mean(class_stats[class_id]['areas'])
            class_stats[class_id]['areas'] = None  # 释放内存
    
    return class_stats

def find_large_objects(label_dir, output_file):
    """
    找出包含超过平均面积的目标框的图片，并将图片名称写入文件
    
    Args:
        label_dir (str): 标签文件目录路径
        output_file (str): 输出文件路径
    """
    # 计算每个类别的平均面积
    class_stats = analyze_bbox_stats(label_dir)
    
    print("各类别统计信息:")
    print("-" * 50)
    for class_id, stats in class_stats.items():
        print(f"类别 {class_id}:")
        print(f"  目标数量: {stats['count']}")
        print(f"  平均面积: {stats['avg_area']:.6f}")
        print(f"  最小面积: {stats['min_area']:.6f}")
        print(f"  最大面积: {stats['max_area']:.6f}")
        print()
    
    # 计算每个类别的平均面积
    class_avg_areas = {class_id: stats['avg_area'] for class_id, stats in class_stats.items()}
    
    # 找出包含超过平均面积的目标框的图片
    large_object_images = set()
    
    for filename in os.listdir(label_dir):
        if not filename.endswith('.txt') or filename == 'classes.txt':
            continue
            
        file_path = os.path.join(label_dir, filename)
        image_name = filename.replace('.txt', '')
        
        # 读取标签文件
        with open(file_path, 'r') as f:
            lines = f.readlines()
            
        # 检查是否有目标框超过该类别的平均面积
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            class_id = int(parts[0])
            width = float(parts[3])
            height = float(parts[4])
            area = width * height
            
            # 如果该类别有计算出的平均面积且当前面积超过平均面积
            if class_id in class_avg_areas and area > 3 * class_avg_areas[class_id]:
                large_object_images.add(image_name)
                break  # 找到一个就够了，跳出循环检查下一个文件
    
    # 将图片名称写入文件
    with open(output_file, 'w') as f:
        for image_name in sorted(large_object_images):
            f.write(image_name + '.jpg' +'\n')
    
    print(f"找到 {len(large_object_images)} 张包含超过平均面积3倍目标框的图片")
    print(f"结果已保存到 {output_file}")

if __name__ == "__main__":
    label_directory = "datasets/labels"
    output_file_path = "large_objects_images1.txt"
    
    find_large_objects(label_directory, output_file_path)
