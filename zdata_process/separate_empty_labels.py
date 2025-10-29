# 文件名：separate_empty_labels.py
# 功能：分离没有标注或标签为空的数据
import os
import shutil
import argparse
from pathlib import Path

def check_label_file(label_path):
    """
    检查标签文件是否为空或不存在
    
    参数:
        label_path: 标签文件路径
    
    返回:
        tuple: (is_empty, is_missing) - (是否为空, 是否缺失)
    """
    if not os.path.exists(label_path):
        return False, True
    
    try:
        with open(label_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            return len(content) == 0, False
    except Exception as e:
        print(f"读取标签文件出错 {label_path}: {e}")
        return False, True

def check_missing_images(image_dir, label_dir):
    """
    检查labels目录中哪些文件没有对应的图片
    
    参数:
        image_dir: 图片目录
        label_dir: 标签目录
    
    返回:
        list: 没有对应图片的标签文件名列表
    """
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # 获取所有图片文件名（不含扩展名）
    image_names = set()
    for root, _, files in os.walk(image_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                name_without_ext = os.path.splitext(file)[0]
                image_names.add(name_without_ext)
    
    # 检查labels目录中的文件
    missing_images = []
    for root, _, files in os.walk(label_dir):
        for file in files:
            if file.endswith('.txt') and file != 'classes.txt':
                name_without_ext = os.path.splitext(file)[0]
                if name_without_ext not in image_names:
                    missing_images.append(file)
                    # print(f"无对应图片的标签文件: {file}")
    
    return missing_images

def separate_empty_labels(image_dir, label_dir, output_dir, copy_mode=True):
    """
    分离没有标注或标签为空的数据
    
    参数:
        image_dir: 图片目录
        label_dir: 标签目录  
        output_dir: 输出目录
        copy_mode: True为复制模式，False为移动模式
    """
    # 创建输出目录结构
    empty_data_dir = os.path.join(output_dir, 'empty_data')
    
    os.makedirs(os.path.join(empty_data_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(empty_data_dir, 'labels'), exist_ok=True)
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    empty_count = 0
    processed_count = 0
    
    print(f"正在扫描目录: {image_dir}")
    
    # 遍历所有图片文件
    for root, _, files in os.walk(image_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(root, file)
                rel_path = os.path.relpath(image_path, image_dir)
                label_path = os.path.join(label_dir, os.path.splitext(rel_path)[0] + '.txt')
                
                processed_count += 1
                is_empty, is_missing = check_label_file(label_path)
                
                if is_missing or is_empty:
                    # 没有标签文件或标签为空
                    if is_missing:
                        print(f"无标签: {rel_path}")
                    else:
                        print(f"空标签: {rel_path}")
                    
                    target_image = os.path.join(empty_data_dir, 'images', os.path.basename(image_path))
                    if copy_mode:
                        shutil.copy2(image_path, target_image)
                    else:
                        shutil.move(image_path, target_image)
                    
                    # 如果标签文件存在，也移动它
                    if os.path.exists(label_path):
                        target_label = os.path.join(empty_data_dir, 'labels', os.path.basename(label_path))
                        if copy_mode:
                            shutil.copy2(label_path, target_label)
                        else:
                            shutil.move(label_path, target_label)
                        print(f"  同时处理标签: {os.path.basename(label_path)}")
                    
                    empty_count += 1
    
    return empty_count, processed_count

def copy_classes_file(label_dir, output_dir):
    """
    复制classes.txt文件到输出目录
    """
    classes_file = os.path.join(label_dir, 'classes.txt')
    if os.path.exists(classes_file):
        target_dir = os.path.join(output_dir, 'empty_data', 'labels')
        target_file = os.path.join(target_dir, 'classes.txt')
        shutil.copy2(classes_file, target_file)
        print(f"已复制classes.txt到: {target_file}")

def main():
    parser = argparse.ArgumentParser(description='分离没有标注或标签为空的数据')
    parser.add_argument('--image-dir', default='datasets/hands_label/images', help='图片目录路径')
    parser.add_argument('--label-dir', default='datasets/hands_label/labels', help='标签目录路径')
    parser.add_argument('--output-dir', default='datasets/hands_label/separated_data', help='输出目录路径')
    parser.add_argument('--move', default=True, action='store_true', help='移动文件而不是复制（默认是复制）')
    parser.add_argument('--copy-classes', action='store_true', default=True, help='复制classes.txt文件')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("分离空标签数据工具")
    print("=" * 60)
    
    # 检查目录是否存在
    if not os.path.exists(args.image_dir):
        print(f"错误: 图片目录不存在 {args.image_dir}")
        return
    
    if not os.path.exists(args.label_dir):
        print(f"错误: 标签目录不存在 {args.label_dir}")
        return
    
    # 确认操作
    mode = "移动" if args.move else "复制"
    response = input(f"\n确定要{mode}没有标注或标签为空的数据到目录 '{args.output_dir}' 吗？(y/N): ")
    if response.lower() != 'y':
        print("操作已取消")
        return
    
    # 检查labels中没有对应图片的文件
    print(f"\n检查labels中没有对应图片的文件...")
    missing_images = check_missing_images(args.image_dir, args.label_dir)
    if missing_images:
        print(f"发现 {len(missing_images)} 个标签文件没有对应的图片:")
        for label_file in missing_images:
            print(f"  - {label_file}")
    else:
        print("所有标签文件都有对应的图片")
    
    # 执行分离
    print(f"\n开始处理...")
    empty_count, processed_count = separate_empty_labels(
        args.image_dir, args.label_dir, args.output_dir, not args.move
    )
    
    # 复制classes.txt文件
    if args.copy_classes:
        copy_classes_file(args.label_dir, args.output_dir)
    
    # 输出结果
    print("\n" + "=" * 60)
    print("分离完成！")
    print(f"处理图片总数: {processed_count}")
    print(f"空标签/无标签图片数量: {empty_count}")
    print(f"正常图片数量: {processed_count - empty_count}")
    if missing_images:
        print(f"无对应图片的标签文件数量: {len(missing_images)}")
    print(f"\n输出目录结构:")
    print(f"  {args.output_dir}/")
    print(f"  └── empty_data/")
    print(f"      ├── images/  ({empty_count} 个文件)")
    print(f"      └── labels/  (对应的标签文件)")

if __name__ == "__main__":
    main()
