# 文件名：evaluate_inference.py - 推理结果评估工具
import argparse
import os
import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import shutil

def parse_args():
    parser = argparse.ArgumentParser("推理结果评估工具")
    parser.add_argument("--model", type=str, default="runs/defect/defect_yolo/weights/last.pt", help="训练好的模型路径")
    parser.add_argument("--data_dir", type=str, default="clean_dataset/edge2/sliced/train", help="数据集目录，包含images和labels文件夹")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU阈值，用于判断检测是否匹配")
    parser.add_argument("--device", type=str, default="0", help="推理设备")
    parser.add_argument("--output_dir", type=str, default="runs/evaluation_results", help="评估结果保存目录")
    parser.add_argument("--save_plots", action="store_true", default=True, help="保存评估图表")
    parser.add_argument("--save_error_cases", action="store_true", default=True, help="保存漏检和误检案例")
    return parser.parse_args()

def load_ground_truth(labels_dir, image_files, model):
    """加载真实标签"""
    gt_data = {}
    
    for img_path in image_files:
        img_name = Path(img_path).stem
        label_path = labels_dir / f"{img_name}.txt"
        
        if label_path.exists():
            gt_boxes = []
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        gt_boxes.append([class_id, x_center, y_center, width, height])
            gt_data[img_name] = gt_boxes
        else:
            gt_data[img_name] = []
    
    return gt_data

def calculate_iou(box1, box2):
    """计算两个边界框的IoU"""
    # box格式: [x_center, y_center, width, height]
    x1_min = box1[0] - box1[2] / 2
    y1_min = box1[1] - box1[3] / 2
    x1_max = box1[0] + box1[2] / 2
    y1_max = box1[1] + box1[3] / 2
    
    x2_min = box2[0] - box2[2] / 2
    y2_min = box2[1] - box2[3] / 2
    x2_max = box2[0] + box2[2] / 2
    y2_max = box2[1] + box2[3] / 2
    
    # 计算交集
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # 计算并集
    box1_area = box1[2] * box1[3]
    box2_area = box2[2] * box2[3]
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def match_detections(gt_boxes, pred_boxes, iou_threshold):
    """匹配检测结果和真实标签"""
    matched_gt = set()
    matched_pred = set()
    matches = []
    
    for pred_idx, pred_box in enumerate(pred_boxes):
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
                
            # 检查类别是否匹配
            if pred_box[0] != gt_box[0]:
                continue
                
            iou = calculate_iou(pred_box[1:], gt_box[1:])
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_gt_idx != -1:
            matched_gt.add(best_gt_idx)
            matched_pred.add(pred_idx)
            matches.append((pred_idx, best_gt_idx, best_iou))
    
    return matches, matched_gt, matched_pred

def draw_boxes_on_image(image, boxes, color, thickness=2):
    """在图片上绘制边界框"""
    img_copy = image.copy()
    for box in boxes:
        x_center, y_center, width, height = box[1:5]
        x_min = int((x_center - width/2) * img_copy.shape[1])
        y_min = int((y_center - height/2) * img_copy.shape[0])
        x_max = int((x_center + width/2) * img_copy.shape[1])
        y_max = int((y_center + height/2) * img_copy.shape[0])
        
        cv2.rectangle(img_copy, (x_min, y_min), (x_max, y_max), color, thickness)
    return img_copy

def save_error_cases(results, gt_data, output_dir, model):
    """保存漏检和误检案例"""
    error_dir = Path(output_dir) / "error_cases"
    miss_dir = error_dir / "missed_detections"  # 漏检
    false_dir = error_dir / "false_detections"   # 误检
    
    miss_dir.mkdir(parents=True, exist_ok=True)
    false_dir.mkdir(parents=True, exist_ok=True)
    
    print("保存错误案例...")
    
    for i, result in enumerate(results):
        img_name = Path(result.path).stem
        gt_boxes = gt_data.get(img_name, [])
        
        # 获取图片尺寸
        img_height, img_width = result.orig_shape[:2]
        
        # 获取预测结果并转换为归一化坐标
        pred_boxes = []
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls.cpu().numpy()[0])
                conf_score = float(box.conf.cpu().numpy()[0])
                x_center, y_center, width, height = box.xywh.cpu().numpy()[0]
                
                # 转换为归一化坐标
                x_center_norm = x_center / img_width
                y_center_norm = y_center / img_height
                width_norm = width / img_width
                height_norm = height / img_height
                
                pred_boxes.append([class_id, x_center_norm, y_center_norm, width_norm, height_norm, conf_score])
        
        # 匹配检测结果
        matches, matched_gt, matched_pred = match_detections(gt_boxes, pred_boxes, 0.5)
        
        # 检查是否有漏检或误检
        has_missed = len(gt_boxes) > len(matched_gt)
        has_false = len(pred_boxes) > len(matched_pred)
        
        if has_missed or has_false:
            # 读取原图
            img_path = result.path
            image = cv2.imread(str(img_path))
            if image is None:
                continue
                
            # 保存漏检案例
            if has_missed:
                missed_boxes = [gt_boxes[i] for i in range(len(gt_boxes)) if i not in matched_gt]
                img_with_missed = draw_boxes_on_image(image, missed_boxes, (0, 0, 255), 3)  # 红色框表示漏检
                
                # 添加文字说明
                cv2.putText(img_with_missed, f"Missed: {len(missed_boxes)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                miss_path = miss_dir / f"{img_name}_missed.jpg"
                cv2.imwrite(str(miss_path), img_with_missed)
            
            # 保存误检案例
            if has_false:
                false_boxes = [pred_boxes[i] for i in range(len(pred_boxes)) if i not in matched_pred]
                img_with_false = draw_boxes_on_image(image, false_boxes, (0, 255, 0), 3)  # 绿色框表示误检
                
                # 添加文字说明
                cv2.putText(img_with_false, f"False: {len(false_boxes)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                false_path = false_dir / f"{img_name}_false.jpg"
                cv2.imwrite(str(false_path), img_with_false)
    
    print(f"错误案例已保存到: {error_dir}")
    print(f"漏检案例: {miss_dir}")
    print(f"误检案例: {false_dir}")

def evaluate_predictions(model, data_dir, conf, iou_threshold, device):
    """评估预测结果"""
    data_path = Path(data_dir)
    images_dir = data_path / "images"
    labels_dir = data_path / "labels"
    
    # 获取所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))
    
    print(f"找到 {len(image_files)} 张图片")
    
    # 加载真实标签
    print("加载真实标签...")
    gt_data = load_ground_truth(labels_dir, image_files, model)
    
    # 运行推理
    print("运行推理...")
    results = model.predict(
        source=str(images_dir),
        conf=conf,
        device=device,
        save=False,
        verbose=False
    )
    
    # 评估结果
    print("评估结果...")
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    class_stats = {}
    
    for i, result in enumerate(results):
        img_name = Path(result.path).stem
        gt_boxes = gt_data.get(img_name, [])
        
        # 获取图片尺寸
        img_height, img_width = result.orig_shape[:2]
        
        # 获取预测结果并转换为归一化坐标
        pred_boxes = []
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls.cpu().numpy()[0])
                conf_score = float(box.conf.cpu().numpy()[0])
                x_center, y_center, width, height = box.xywh.cpu().numpy()[0]
                
                # 转换为归一化坐标
                x_center_norm = x_center / img_width
                y_center_norm = y_center / img_height
                width_norm = width / img_width
                height_norm = height / img_height
                
                pred_boxes.append([class_id, x_center_norm, y_center_norm, width_norm, height_norm])
        
        # 匹配检测结果
        matches, matched_gt, matched_pred = match_detections(gt_boxes, pred_boxes, iou_threshold)
        
        # 统计
        tp = len(matches)
        fp = len(pred_boxes) - len(matched_pred)
        fn = len(gt_boxes) - len(matched_gt)
        
        total_gt += len(gt_boxes)
        total_pred += len(pred_boxes)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
        # 按类别统计
        for match in matches:
            pred_idx, gt_idx, iou = match
            class_id = pred_boxes[pred_idx][0]
            class_name = model.names[class_id]
            
            if class_name not in class_stats:
                class_stats[class_name] = {'tp': 0, 'fp': 0, 'fn': 0}
            
            class_stats[class_name]['tp'] += 1
        
        # 统计假阳性
        for pred_idx in range(len(pred_boxes)):
            if pred_idx not in matched_pred:
                class_id = pred_boxes[pred_idx][0]
                class_name = model.names[class_id]
                if class_name not in class_stats:
                    class_stats[class_name] = {'tp': 0, 'fp': 0, 'fn': 0}
                class_stats[class_name]['fp'] += 1
        
        # 统计假阴性
        for gt_idx in range(len(gt_boxes)):
            if gt_idx not in matched_gt:
                class_id = gt_boxes[gt_idx][0]
                class_name = model.names[class_id]
                if class_name not in class_stats:
                    class_stats[class_name] = {'tp': 0, 'fp': 0, 'fn': 0}
                class_stats[class_name]['fn'] += 1
    
    return {
        'total_gt': total_gt,
        'total_pred': total_pred,
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_fn': total_fn,
        'class_stats': class_stats,
        'num_images': len(image_files),
        'results': results,
        'gt_data': gt_data
    }

def calculate_metrics(stats):
    """计算评估指标"""
    tp = stats['total_tp']
    fp = stats['total_fp']
    fn = stats['total_fn']
    
    # 整体指标
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # 按类别计算指标
    class_metrics = {}
    for class_name, class_stat in stats['class_stats'].items():
        tp_cls = class_stat['tp']
        fp_cls = class_stat['fp']
        fn_cls = class_stat['fn']
        
        precision_cls = tp_cls / (tp_cls + fp_cls) if (tp_cls + fp_cls) > 0 else 0
        recall_cls = tp_cls / (tp_cls + fn_cls) if (tp_cls + fn_cls) > 0 else 0
        f1_cls = 2 * precision_cls * recall_cls / (precision_cls + recall_cls) if (precision_cls + recall_cls) > 0 else 0
        
        class_metrics[class_name] = {
            'precision': precision_cls,
            'recall': recall_cls,
            'f1_score': f1_cls,
            'tp': tp_cls,
            'fp': fp_cls,
            'fn': fn_cls
        }
    
    return {
        'overall': {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'tp': tp,
            'fp': fp,
            'fn': fn
        },
        'per_class': class_metrics
    }

def save_evaluation_report(metrics, stats, output_dir, model_path, conf, iou_threshold):
    """保存评估报告"""
    report = {
        'timestamp': datetime.now().isoformat(),
        'model_path': model_path,
        'confidence_threshold': conf,
        'iou_threshold': iou_threshold,
        'num_images': stats['num_images'],
        'overall_metrics': metrics['overall'],
        'per_class_metrics': metrics['per_class'],
        'raw_statistics': stats
    }
    
    # 保存JSON报告
    report_path = os.path.join(output_dir, "evaluation_report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # 保存文本报告
    txt_path = os.path.join(output_dir, "evaluation_report.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=== YOLO推理结果评估报告 ===\n\n")
        f.write(f"评估时间: {report['timestamp']}\n")
        f.write(f"模型路径: {model_path}\n")
        f.write(f"置信度阈值: {conf}\n")
        f.write(f"IoU阈值: {iou_threshold}\n")
        f.write(f"评估图片数量: {stats['num_images']}\n\n")
        
        f.write("=== 整体指标 ===\n")
        f.write(f"精确率 (Precision): {metrics['overall']['precision']:.4f}\n")
        f.write(f"召回率 (Recall): {metrics['overall']['recall']:.4f}\n")
        f.write(f"F1分数: {metrics['overall']['f1_score']:.4f}\n")
        f.write(f"真阳性 (TP): {metrics['overall']['tp']}\n")
        f.write(f"假阳性 (FP): {metrics['overall']['fp']}\n")
        f.write(f"假阴性 (FN): {metrics['overall']['fn']}\n\n")
        
        f.write("=== 各类别指标 ===\n")
        for class_name, class_metric in metrics['per_class'].items():
            f.write(f"\n{class_name}:\n")
            f.write(f"  精确率: {class_metric['precision']:.4f}\n")
            f.write(f"  召回率: {class_metric['recall']:.4f}\n")
            f.write(f"  F1分数: {class_metric['f1_score']:.4f}\n")
            f.write(f"  TP: {class_metric['tp']}, FP: {class_metric['fp']}, FN: {class_metric['fn']}\n")
    
    print(f"评估报告已保存到: {report_path}")
    print(f"文本报告已保存到: {txt_path}")
    
    return report

def create_evaluation_plots(metrics, output_dir):
    """创建评估图表"""
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 整体指标柱状图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 整体指标
    overall = metrics['overall']
    metrics_names = ['Precision', 'Recall', 'F1-Score']
    metrics_values = [overall['precision'], overall['recall'], overall['f1_score']]
    
    ax1.bar(metrics_names, metrics_values, color=['skyblue', 'lightgreen', 'salmon'])
    ax1.set_title('整体评估指标')
    ax1.set_ylabel('分数')
    ax1.set_ylim(0, 1)
    
    for i, v in enumerate(metrics_values):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # 各类别F1分数
    classes = list(metrics['per_class'].keys())
    f1_scores = [metrics['per_class'][cls]['f1_score'] for cls in classes]
    
    ax2.bar(classes, f1_scores, color='lightcoral')
    ax2.set_title('各类别F1分数')
    ax2.set_ylabel('F1分数')
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis='x', rotation=45)
    
    for i, v in enumerate(f1_scores):
        ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evaluation_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 各类别详细指标
    if len(classes) > 1:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        precision_scores = [metrics['per_class'][cls]['precision'] for cls in classes]
        recall_scores = [metrics['per_class'][cls]['recall'] for cls in classes]
        
        x = np.arange(len(classes))
        width = 0.35
        
        ax.bar(x - width/2, precision_scores, width, label='Precision', color='skyblue')
        ax.bar(x + width/2, recall_scores, width, label='Recall', color='lightgreen')
        
        ax.set_xlabel('类别')
        ax.set_ylabel('分数')
        ax.set_title('各类别精确率和召回率')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45)
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'per_class_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()

def main():
    args = parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    try:
        # 加载模型
        print(f"加载模型: {args.model}")
        model = YOLO(args.model)
        
        # 评估预测结果
        print("开始评估...")
        stats = evaluate_predictions(
            model=model,
            data_dir=args.data_dir,
            conf=args.conf,
            iou_threshold=args.iou_threshold,
            device=args.device
        )
        
        # 计算指标
        print("计算评估指标...")
        metrics = calculate_metrics(stats)
        
        # 保存报告
        print("保存评估报告...")
        report = save_evaluation_report(
            metrics=metrics,
            stats=stats,
            output_dir=str(output_dir),
            model_path=args.model,
            conf=args.conf,
            iou_threshold=args.iou_threshold
        )
        
        # 创建图表
        if args.save_plots:
            print("创建评估图表...")
            create_evaluation_plots(metrics, str(output_dir))
        
        # 保存错误案例
        if args.save_error_cases:
            print("保存错误案例...")
            save_error_cases(stats['results'], stats['gt_data'], str(output_dir), model)
        
        # 打印结果摘要
        print("\n=== 评估结果摘要 ===")
        print(f"评估图片数量: {stats['num_images']}")
        print(f"整体精确率: {metrics['overall']['precision']:.4f}")
        print(f"整体召回率: {metrics['overall']['recall']:.4f}")
        print(f"整体F1分数: {metrics['overall']['f1_score']:.4f}")
        print(f"真阳性: {metrics['overall']['tp']}")
        print(f"假阳性: {metrics['overall']['fp']}")
        print(f"假阴性: {metrics['overall']['fn']}")
        
        print(f"\n评估结果已保存到: {output_dir}")
        
    except Exception as e:
        print(f"评估过程中出现错误: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
