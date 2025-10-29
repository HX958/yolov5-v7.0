# 文件名：official_evaluate.py - 基于YOLO官方验证方法的评估工具
import argparse
import os
import json
import yaml
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser("基于YOLO官方验证方法的评估工具")
    parser.add_argument("--model", type=str, required=True, help="训练好的模型路径")
    parser.add_argument("--data", type=str, required=True, help="数据集配置文件路径或数据集目录")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU阈值")
    parser.add_argument("--device", type=str, default="0", help="推理设备")
    parser.add_argument("--output_dir", type=str, default="runs/official_evaluation", help="评估结果保存目录")
    parser.add_argument("--save_plots", action="store_true", default=True, help="保存评估图表")
    parser.add_argument("--save_json", action="store_true", default=True, help="保存JSON格式结果")
    parser.add_argument("--save_txt", action="store_true", default=True, help="保存文本格式结果")
    parser.add_argument("--save_csv", action="store_true", default=True, help="保存CSV格式结果")
    return parser.parse_args()

def create_data_yaml(data_dir, output_dir):
    """创建数据集配置文件"""
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    labels_dir = data_path / "labels"
    
    # 检查目录是否存在
    if not images_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"标签目录不存在: {labels_dir}")
    
    # 获取类别名称
    classes_file = data_path / "classes.txt"
    if classes_file.exists():
        with open(classes_file, 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f if line.strip()]
    else:
        # 从标签文件中推断类别
        class_names = set()
        for label_file in labels_dir.glob("*.txt"):
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_names.add(int(parts[0]))
        
        class_names = [f"class_{i}" for i in sorted(class_names)]
    
    # 创建数据集配置
    data_config = {
        'path': str(data_path.absolute()),
        'train': 'images',
        'val': 'images',
        'test': 'images',
        'nc': len(class_names),
        'names': class_names
    }
    
    # 保存配置文件
    yaml_path = Path(output_dir) / "dataset.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    return yaml_path

def run_official_validation(model_path, data_config, args):
    """运行官方验证"""
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    
    print("开始官方验证...")
    metrics = model.val(
        data=str(data_config),
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save_json=args.save_json,
        save_txt=args.save_txt,
        save=True,
        plots=True,
        verbose=True
    )
    
    return model, metrics

def extract_metrics(metrics, model):
    """提取评估指标"""
    results = {
        'timestamp': datetime.now().isoformat(),
        'model_info': {
            'model_path': str(model.ckpt_path) if hasattr(model, 'ckpt_path') else 'Unknown',
            'model_type': str(type(model).__name__),
            'num_classes': len(model.names)
        },
        'overall_metrics': {
            'mAP50': float(metrics.box.map50),
            'mAP75': float(metrics.box.map75),
            'mAP50_95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
            'f1_score': float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr)) if (metrics.box.mp + metrics.box.mr) > 0 else 0.0
        },
        'per_class_metrics': {}
    }
    
    # 按类别提取指标
    if hasattr(metrics.box, 'maps') and len(metrics.box.maps) > 0:
        for i, map50 in enumerate(metrics.box.maps):
            class_name = model.names[i] if i < len(model.names) else f"Class_{i}"
            results['per_class_metrics'][class_name] = {
                'mAP50': float(map50),
                'class_id': i
            }
    
    return results

def save_evaluation_report(results, output_dir, args):
    """保存评估报告"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存JSON报告
    json_path = output_path / "official_evaluation_report.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 保存文本报告
    txt_path = output_path / "official_evaluation_report.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=== YOLO官方验证结果报告 ===\n\n")
        f.write(f"评估时间: {results['timestamp']}\n")
        f.write(f"模型路径: {results['model_info']['model_path']}\n")
        f.write(f"模型类型: {results['model_info']['model_type']}\n")
        f.write(f"类别数量: {results['model_info']['num_classes']}\n")
        f.write(f"图像尺寸: {args.imgsz}\n")
        f.write(f"批次大小: {args.batch}\n")
        f.write(f"置信度阈值: {args.conf}\n")
        f.write(f"IoU阈值: {args.iou}\n\n")
        
        f.write("=== 整体指标 ===\n")
        f.write(f"mAP50: {results['overall_metrics']['mAP50']:.4f}\n")
        f.write(f"mAP75: {results['overall_metrics']['mAP75']:.4f}\n")
        f.write(f"mAP50-95: {results['overall_metrics']['mAP50_95']:.4f}\n")
        f.write(f"精确率 (Precision): {results['overall_metrics']['precision']:.4f}\n")
        f.write(f"召回率 (Recall): {results['overall_metrics']['recall']:.4f}\n")
        f.write(f"F1分数: {results['overall_metrics']['f1_score']:.4f}\n\n")
        
        if results['per_class_metrics']:
            f.write("=== 各类别mAP50 ===\n")
            for class_name, metrics in results['per_class_metrics'].items():
                f.write(f"{class_name}: {metrics['mAP50']:.4f}\n")
    
    # 保存CSV报告
    if args.save_csv and results['per_class_metrics']:
        csv_path = output_path / "per_class_metrics.csv"
        df_data = []
        for class_name, metrics in results['per_class_metrics'].items():
            df_data.append({
                'class_name': class_name,
                'class_id': metrics['class_id'],
                'mAP50': metrics['mAP50']
            })
        
        df = pd.DataFrame(df_data)
        df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"评估报告已保存到: {json_path}")
    print(f"文本报告已保存到: {txt_path}")
    if args.save_csv:
        print(f"CSV报告已保存到: {csv_path}")
    
    return json_path, txt_path

def create_visualization_plots(results, output_dir):
    """创建可视化图表"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    output_path = Path(output_dir)
    
    # 1. 整体指标柱状图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 整体指标
    overall = results['overall_metrics']
    metrics_names = ['mAP50', 'mAP75', 'mAP50-95', 'Precision', 'Recall', 'F1-Score']
    metrics_values = [
        overall['mAP50'], overall['mAP75'], overall['mAP50_95'],
        overall['precision'], overall['recall'], overall['f1_score']
    ]
    
    bars = ax1.bar(metrics_names, metrics_values, color=['skyblue', 'lightgreen', 'salmon', 'gold', 'lightcoral', 'lightblue'])
    ax1.set_title('整体评估指标')
    ax1.set_ylabel('分数')
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='x', rotation=45)
    
    for i, v in enumerate(metrics_values):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # 各类别mAP50
    if results['per_class_metrics']:
        classes = list(results['per_class_metrics'].keys())
        mAP50_scores = [results['per_class_metrics'][cls]['mAP50'] for cls in classes]
        
        ax2.bar(classes, mAP50_scores, color='lightcoral')
        ax2.set_title('各类别mAP50')
        ax2.set_ylabel('mAP50分数')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='x', rotation=45)
        
        for i, v in enumerate(mAP50_scores):
            ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    else:
        ax2.text(0.5, 0.5, '无类别数据', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('各类别mAP50')
    
    plt.tight_layout()
    plt.savefig(output_path / 'official_evaluation_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 指标对比雷达图
    if results['per_class_metrics']:
        fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
        
        categories = list(results['per_class_metrics'].keys())
        values = [results['per_class_metrics'][cat]['mAP50'] for cat in categories]
        
        angles = [n / float(len(categories)) * 2 * 3.14159 for n in range(len(categories))]
        angles += angles[:1]  # 闭合图形
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label='mAP50')
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('各类别mAP50雷达图', pad=20)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(output_path / 'per_class_radar.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    args = parse_args()
    
    try:
        # 创建输出目录
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 检查输入是否为数据集目录
        data_path = Path(args.data)
        if data_path.is_dir():
            # 如果是目录，创建数据集配置文件
            print("检测到数据集目录，创建配置文件...")
            data_config = create_data_yaml(data_path, output_dir)
        else:
            # 如果是文件，直接使用
            data_config = data_path
        
        # 运行官方验证
        model, metrics = run_official_validation(args.model, data_config, args)
        
        # 提取指标
        print("提取评估指标...")
        results = extract_metrics(metrics, model)
        
        # 保存报告
        print("保存评估报告...")
        json_path, txt_path = save_evaluation_report(results, output_dir, args)
        
        # 创建可视化图表
        if args.save_plots:
            print("创建可视化图表...")
            create_visualization_plots(results, output_dir)
        
        # 打印结果摘要
        print("\n=== 官方验证结果摘要 ===")
        print(f"mAP50: {results['overall_metrics']['mAP50']:.4f}")
        print(f"mAP75: {results['overall_metrics']['mAP75']:.4f}")
        print(f"mAP50-95: {results['overall_metrics']['mAP50_95']:.4f}")
        print(f"精确率: {results['overall_metrics']['precision']:.4f}")
        print(f"召回率: {results['overall_metrics']['recall']:.4f}")
        print(f"F1分数: {results['overall_metrics']['f1_score']:.4f}")
        
        if results['per_class_metrics']:
            print("\n=== 各类别mAP50 ===")
            for class_name, metrics in results['per_class_metrics'].items():
                print(f"{class_name}: {metrics['mAP50']:.4f}")
        
        print(f"\n评估结果已保存到: {output_dir}")
        print(f"详细结果保存在: {metrics.save_dir}")
        
    except Exception as e:
        print(f"评估过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
