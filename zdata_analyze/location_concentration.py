# 位置、集中度分析，相比直接生成位置热力图查看，这种方式得出的结论有较大误差
# 以前100个文件为例，分析目标区域偏好（偏上还是偏下，偏左还是偏右，还是偏中央）和分布特征（集中还是分散）
import glob
import numpy as np
from collections import defaultdict

# 加载数据
position_data = defaultdict(list)
label_files = glob.glob('datasets/labels/*.txt')
label_files = [f for f in label_files if not f.endswith('classes.txt')]

print(f'分析 {len(label_files)} 个标签文件...')

for label_file in label_files:  # 只分析前100个文件作为示例
    try:
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if not lines or (len(lines) == 1 and lines[0].strip() == ''): # 检查是否是空行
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
    except:
        continue

# 分析每个类别
for class_id, positions in position_data.items():
    if len(positions) == 0:
        continue
        
    positions = np.array(positions)
    x_centers = positions[:, 0]
    y_centers = positions[:, 1]
    
    print(f'\n类别 {class_id} 分析:')
    print(f'  目标数量: {len(positions)}')
    print(f'  X位置范围: [{x_centers.min():.3f}, {x_centers.max():.3f}]')
    print(f'  Y位置范围: [{y_centers.min():.3f}, {y_centers.max():.3f}]')
    print(f'  X位置均值: {x_centers.mean():.3f} (标准差: {x_centers.std():.3f})')
    print(f'  Y位置均值: {y_centers.mean():.3f} (标准差: {y_centers.std():.3f})')
    
    # 分布特征分析
    x_std = x_centers.std()
    y_std = y_centers.std()
    
    if x_std < 0.1 and y_std < 0.1:
        print(f'  分布特征: 高度集中分布')
    elif x_std > 0.3 or y_std > 0.3:
        print(f'  分布特征: 高度分散分布')
    else:
        print(f'  分布特征: 中等分散分布')
    
    # 区域偏好分析
    center_x = x_centers.mean()
    center_y = y_centers.mean()
    
    if center_x < 0.3:
        x_preference = '左侧'
    elif center_x > 0.7:
        x_preference = '右侧'
    else:
        x_preference = '中央'
        
    if center_y < 0.3:
        y_preference = '上方'
    elif center_y > 0.7:
        y_preference = '下方'
    else:
        y_preference = '中央'
    
    print(f'  位置偏好: x：{x_preference}，y: {y_preference}')
