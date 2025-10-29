#!/usr/bin/env python3
"""
位置热力图解读指南
详细说明如何解读YOLO标签位置热力图
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict
import glob
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def create_heatmap_guide():
    """创建热力图解读指南图"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 坐标系统说明
    ax1 = axes[0, 0]
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_title('YOLO坐标系统说明', fontsize=14, fontweight='bold')
    
    # 添加坐标轴标签
    ax1.text(0.5, -0.05, 'X轴: 0(左) → 1(右)', ha='center', fontsize=12)
    ax1.text(-0.05, 0.5, 'Y轴: 0(上) → 1(下)', va='center', rotation=90, fontsize=12)
    
    # 添加角落标注
    ax1.text(0.05, 0.95, '(0,0)\n左上角', ha='left', va='top', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax1.text(0.95, 0.95, '(1,0)\n右上角', ha='right', va='top', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax1.text(0.05, 0.05, '(0,1)\n左下角', ha='left', va='bottom', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax1.text(0.95, 0.05, '(1,1)\n右下角', ha='right', va='bottom', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    
    # 添加中心点
    ax1.plot(0.5, 0.5, 'ro', markersize=8)
    ax1.text(0.5, 0.5, '中心点\n(0.5,0.5)', ha='center', va='center', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow"))
    
    ax1.set_xlabel('X位置')
    ax1.set_ylabel('Y位置')
    ax1.grid(True, alpha=0.3)
    
    # 2. 热力图颜色含义
    ax2 = axes[0, 1]
    # 创建示例热力图数据
    sample_data = np.array([
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
        [3, 4, 5, 6, 7],
        [4, 5, 6, 7, 8]
    ])
    
    im = ax2.imshow(sample_data, cmap='YlOrRd', aspect='equal')
    ax2.set_title('热力图颜色含义', fontsize=14, fontweight='bold')
    ax2.set_xlabel('网格X位置')
    ax2.set_ylabel('网格Y位置')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label('目标数量', rotation=270, labelpad=15)
    
    # 添加数值标注
    for i in range(5):
        for j in range(5):
            ax2.text(j, i, f'{sample_data[i, j]}', ha='center', va='center', 
                    color='white' if sample_data[i, j] > 4 else 'black', fontweight='bold')
    
    # 3. 分布模式示例
    ax3 = axes[1, 0]
    ax3.set_title('常见分布模式', fontsize=14, fontweight='bold')
    
    # 创建不同的分布模式示例
    patterns = {
        '集中分布': np.array([[0,0,0,0,0], [0,0,0,0,0], [0,0,8,0,0], [0,0,0,0,0], [0,0,0,0,0]]),
        '边缘分布': np.array([[3,0,0,0,3], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [3,0,0,0,3]]),
        '分散分布': np.array([[1,0,2,0,1], [0,1,0,1,0], [2,0,1,0,2], [0,1,0,1,0], [1,0,2,0,1]])
    }
    
    # 显示集中分布
    im3 = ax3.imshow(patterns['集中分布'], cmap='YlOrRd', aspect='equal')
    ax3.set_title('集中分布模式\n目标集中在中心区域', fontsize=12)
    ax3.set_xlabel('网格X位置')
    ax3.set_ylabel('网格Y位置')
    
    # 4. 实际数据分析示例
    ax4 = axes[1, 1]
    ax4.set_title('实际数据分析示例', fontsize=14, fontweight='bold')
    
    # 模拟实际数据
    real_data = np.random.poisson(2, (10, 10))
    # 在中心区域增加密度
    real_data[3:7, 3:7] += np.random.poisson(3, (4, 4))
    
    im4 = ax4.imshow(real_data, cmap='YlOrRd', aspect='equal')
    ax4.set_xlabel('网格X位置')
    ax4.set_ylabel('网格Y位置')
    
    # 添加颜色条
    cbar4 = plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    cbar4.set_label('目标数量', rotation=270, labelpad=15)
    
    plt.tight_layout()
    plt.savefig('heatmap_interpretation_guide.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_your_heatmap(labels_dir="datasets/labels"):
    """分析您的实际热力图数据"""
    
    print("="*60)
    print("您的数据热力图分析")
    print("="*60)
    
    # 加载数据
    position_data = defaultdict(list)
    label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
    label_files = [f for f in label_files if not f.endswith("classes.txt")]
    
    print(f"分析 {len(label_files)} 个标签文件...")
    
    for label_file in label_files:
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines or (len(lines) == 1 and lines[0].strip() == ''):
                continue
            
            for line in lines:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        position_data[class_id].append([x_center, y_center])
        except Exception as e:
            continue
    
    # 分析每个类别
    for class_id, positions in position_data.items():
        if len(positions) == 0:
            continue
            
        positions = np.array(positions)
        x_centers = positions[:, 0]
        y_centers = positions[:, 1]
        
        print(f"\n类别 {class_id} 分析:")
        print(f"  目标数量: {len(positions)}")
        print(f"  X位置范围: [{x_centers.min():.3f}, {x_centers.max():.3f}]")
        print(f"  Y位置范围: [{y_centers.min():.3f}, {y_centers.max():.3f}]")
        print(f"  X位置均值: {x_centers.mean():.3f} (标准差: {x_centers.std():.3f})")
        print(f"  Y位置均值: {y_centers.mean():.3f} (标准差: {y_centers.std():.3f})")
        
        # 分布特征分析
        x_std = x_centers.std()
        y_std = y_centers.std()
        
        if x_std < 0.1 and y_std < 0.1:
            print(f"  分布特征: 高度集中分布")
        elif x_std > 0.3 or y_std > 0.3:
            print(f"  分布特征: 高度分散分布")
        else:
            print(f"  分布特征: 中等分散分布")
        
        # 区域偏好分析
        center_x = x_centers.mean()
        center_y = y_centers.mean()
        
        if center_x < 0.3:
            x_preference = "左侧"
        elif center_x > 0.7:
            x_preference = "右侧"
        else:
            x_preference = "中央"
            
        if center_y < 0.3:
            y_preference = "上方"
        elif center_y > 0.7:
            y_preference = "下方"
        else:
            y_preference = "中央"
        
        print(f"  位置偏好: {x_preference} {y_preference}")


def print_heatmap_reading_tips():
    """打印热力图阅读技巧"""
    
    print("\n" + "="*60)
    print("位置热力图阅读技巧")
    print("="*60)
    
    tips = [
        "1. 颜色深浅 = 目标密度",
        "   - 深红色: 高密度区域，目标集中",
        "   - 浅黄色: 低密度区域，目标稀少",
        "   - 白色: 无目标区域",
        "",
        "2. 分布模式识别:",
        "   - 集中分布: 大部分目标在中心区域",
        "   - 边缘分布: 目标主要分布在图像边缘",
        "   - 均匀分布: 目标在整个图像中均匀分布",
        "   - 聚集分布: 目标形成多个聚集点",
        "",
        "3. 实际应用价值:",
        "   - 数据质量检查: 发现标注偏差",
        "   - 模型训练优化: 了解数据分布特点",
        "   - 数据增强策略: 针对稀疏区域增加样本",
        "   - 模型部署: 了解模型适用场景",
        "",
        "4. 常见问题识别:",
        "   - 如果所有目标都在中心: 可能存在标注偏差",
        "   - 如果分布过于均匀: 可能是合成数据",
        "   - 如果某些区域完全空白: 数据可能不完整",
        "",
        "5. 改进建议:",
        "   - 分布过于集中: 增加边缘区域的训练样本",
        "   - 分布过于分散: 考虑数据清洗或重新标注",
        "   - 存在空白区域: 补充该区域的训练数据"
    ]
    
    for tip in tips:
        print(tip)


if __name__ == "__main__":
    print("生成热力图解读指南...")
    create_heatmap_guide()
    
    print_heatmap_reading_tips()
    
    print("\n分析您的实际数据...")
    analyze_your_heatmap()
