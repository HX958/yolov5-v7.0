#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析漏检和误检的图片
"""
import os
import cv2
import numpy as np
import yaml
from pathlib import Path
import shutil
from ultralytics import YOLO
import json

def load_ground_truth(label_path):
    """加载真实标签"""
    if not os.path.exists(label_path):
        return []
    
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                boxes.append([class_id, x_center, y_center, width, height])
    return boxes

def load_predictions(pred_path):
    """加载预测结果"""
    if not os.path.exists(pred_path):
        return []
    
    boxes = []
    with open(pred_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                conf = float(parts[5])
                boxes.append([class_id, x_center, y_center, width, height, conf])
    return boxes

def calculate_diou(box1, box2):
    """计算两个边界框的DIoU"""
    # 转换为 (x1, y1, x2, y2) 格式
    def xywh_to_xyxy(box):
        x_center, y_center, width, height = box[1:5]
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        return [x1, y1, x2, y2]
    
    box1_xyxy = xywh_to_xyxy(box1)
    box2_xyxy = xywh_to_xyxy(box2)
    
    # 计算交集
    x1 = max(box1_xyxy[0], box2_xyxy[0])
    y1 = max(box1_xyxy[1], box2_xyxy[1])
    x2 = min(box1_xyxy[2], box2_xyxy[2])
    y2 = min(box1_xyxy[3], box2_xyxy[3])
    
    if x2 <= x1 or y2 <= y1:
        intersection = 0.0
    else:
        intersection = (x2 - x1) * (y2 - y1)
    
    # 计算面积
    area1 = (box1_xyxy[2] - box1_xyxy[0]) * (box1_xyxy[3] - box1_xyxy[1])
    area2 = (box2_xyxy[2] - box2_xyxy[0]) * (box2_xyxy[3] - box2_xyxy[1])
    union = area1 + area2 - intersection
    
    # 计算IoU
    iou = intersection / union if union > 0 else 0.0
    
    # 计算DIoU
    # 中心点坐标
    c1_x = (box1_xyxy[0] + box1_xyxy[2]) / 2
    c1_y = (box1_xyxy[1] + box1_xyxy[3]) / 2
    c2_x = (box2_xyxy[0] + box2_xyxy[2]) / 2
    c2_y = (box2_xyxy[1] + box2_xyxy[3]) / 2
    
    # 中心点距离的平方
    c_dist_sq = (c1_x - c2_x) ** 2 + (c1_y - c2_y) ** 2
    
    # 最小外接矩形的对角线距离的平方
    c_x1 = min(box1_xyxy[0], box2_xyxy[0])
    c_y1 = min(box1_xyxy[1], box2_xyxy[1])
    c_x2 = max(box1_xyxy[2], box2_xyxy[2])
    c_y2 = max(box1_xyxy[3], box2_xyxy[3])
    c_diag_sq = (c_x2 - c_x1) ** 2 + (c_y2 - c_y1) ** 2
    
    # DIoU = IoU - (中心点距离^2) / (最小外接矩形对角线^2)
    diou = iou - (c_dist_sq / c_diag_sq) if c_diag_sq > 0 else iou
    
    return diou

def analyze_detections(gt_boxes, pred_boxes, iou_threshold=0.5):
    """分析检测结果，返回漏检和误检"""
    matched_gt = set()
    matched_pred = set()
    
    # 找到匹配的检测
    for i, gt_box in enumerate(gt_boxes):
        for j, pred_box in enumerate(pred_boxes):
            if (gt_box[0] == pred_box[0] and  # 类别相同
                calculate_diou(gt_box, pred_box) >= iou_threshold):
                matched_gt.add(i)
                matched_pred.add(j)
                break
    
    # 漏检：真实标签中没有匹配的预测
    missed_detections = [gt_boxes[i] for i in range(len(gt_boxes)) if i not in matched_gt]
    
    # 误检：预测结果中没有匹配的真实标签
    false_detections = [pred_boxes[i] for i in range(len(pred_boxes)) if i not in matched_pred]
    
    return missed_detections, false_detections

def draw_annotations(image, boxes, color, thickness=2):
    """在图像上绘制边界框"""
    h, w = image.shape[:2]
    
    for box in boxes:
        if len(box) >= 5:
            class_id = int(box[0])
            x_center = box[1] * w
            y_center = box[2] * h
            width = box[3] * w
            height = box[4] * h
            
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
            
            # 添加类别标签
            label = f"Class {class_id}"
            if len(box) > 5:
                label += f" ({box[5]:.2f})"
            
            cv2.putText(image, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)

def analyze_dataset(model_path, data_yaml, output_dir="analysis_results", iou_threshold=0.5):
    """分析整个数据集的漏检和误检"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/missed_detections", exist_ok=True)
    os.makedirs(f"{output_dir}/false_detections", exist_ok=True)
    os.makedirs(f"{output_dir}/missed_images", exist_ok=True)
    os.makedirs(f"{output_dir}/false_images", exist_ok=True)
    
    # 加载数据配置
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # 获取数据集路径
    dataset_root = Path(data_config['path'])
    val_images = dataset_root / data_config['val']
    val_labels = dataset_root / data_config['val'].replace('images', 'labels')
    
    # 加载模型
    model = YOLO(model_path)
    
    # 统计信息
    total_images = 0
    total_gt_instances = 0  # 总真实实例数
    total_pred_instances = 0  # 总预测实例数
    total_missed_instances = 0  # 总漏检实例数
    total_false_instances = 0  # 总误检实例数
    missed_images = 0  # 有漏检的图片数
    false_images = 0  # 有误检的图片数
    
    # 分析每张图片
    for img_path in val_images.glob('*.jpg'):
        total_images += 1
        print(f"处理图片 {total_images}: {img_path.name}")
        
        # 获取对应的标签文件
        label_path = val_labels / (img_path.stem + '.txt')
        
        # 加载真实标签和预测结果
        gt_boxes = load_ground_truth(str(label_path))
        total_gt_instances += len(gt_boxes)  # 累计真实实例数
        
        # 使用模型预测
        results = model(str(img_path), conf=0.25,imgsz=640)
        
        pred_boxes = []
        
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                # 转换为YOLO格式 (class_id, x_center, y_center, width, height, conf)
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = xyxy
                img_h, img_w = results[0].orig_img.shape[:2]
                x_center = (x1 + x2) / 2 / img_w
                y_center = (y1 + y2) / 2 / img_h
                width = (x2 - x1) / img_w
                height = (y2 - y1) / img_h
                pred_boxes.append([class_id, x_center, y_center, width, height, conf])
        
        total_pred_instances += len(pred_boxes)  # 累计预测实例数
        
        # 分析漏检和误检
        missed, false = analyze_detections(gt_boxes, pred_boxes, iou_threshold)
        
        # 统计实例数量
        total_missed_instances += len(missed)
        total_false_instances += len(false)
        
        if missed:
            missed_images += 1
            # 保存漏检图片
            img = cv2.imread(str(img_path))
            draw_annotations(img, gt_boxes, (0, 0, 255), 2)  # 红色：真实标签
            draw_annotations(img, pred_boxes, (0, 255, 0), 2)  # 绿色：预测结果
            
            # 添加文字说明
            cv2.putText(img, f"Missed: {len(missed)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imwrite(f"{output_dir}/missed_images/{img_path.name}", img)
            
            # 保存漏检信息
            with open(f"{output_dir}/missed_detections/{img_path.stem}.txt", 'w') as f:
                for box in missed:
                    f.write(f"{box[0]} {box[1]} {box[2]} {box[3]} {box[4]}\n")
        
        if false:
            false_images += 1
            # 保存误检图片
            img = cv2.imread(str(img_path))
            draw_annotations(img, gt_boxes, (0, 0, 255), 2)  # 红色：真实标签
            draw_annotations(img, pred_boxes, (0, 255, 0), 2)  # 绿色：预测结果
            
            # 添加文字说明
            cv2.putText(img, f"False: {len(false)}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imwrite(f"{output_dir}/false_images/{img_path.name}", img)
            
            # 保存误检信息
            with open(f"{output_dir}/false_detections/{img_path.stem}.txt", 'w') as f:
                for box in false:
                    f.write(f"{box[0]} {box[1]} {box[2]} {box[3]} {box[4]} {box[5]}\n")
    
    # 生成分析报告
    report = {
        "total_images": total_images,
        "total_gt_instances": total_gt_instances,
        "total_pred_instances": total_pred_instances,
        "total_missed_instances": total_missed_instances,
        "total_false_instances": total_false_instances,
        "missed_images": missed_images,
        "false_images": false_images,
        "missed_rate_by_instances": total_missed_instances / total_gt_instances if total_gt_instances > 0 else 0,
        "false_rate_by_instances": total_false_instances / total_pred_instances if total_pred_instances > 0 else 0,
        "missed_rate_by_images": missed_images / total_images if total_images > 0 else 0,
        "false_rate_by_images": false_images / total_images if total_images > 0 else 0
    }
    
    with open(f"{output_dir}/analysis_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n分析完成！")
    print(f"总图片数: {total_images}")
    print(f"总真实实例数: {total_gt_instances}")
    print(f"总预测实例数: {total_pred_instances}")
    print(f"总漏检实例数: {total_missed_instances}")
    print(f"总误检实例数: {total_false_instances}")
    print(f"有漏检的图片数: {missed_images}")
    print(f"有误检的图片数: {false_images}")
    print(f"漏检率(按实例): {report['missed_rate_by_instances']:.2%}")
    print(f"误检率(按实例): {report['false_rate_by_instances']:.2%}")
    print(f"漏检率(按图片): {report['missed_rate_by_images']:.2%}")
    print(f"误检率(按图片): {report['false_rate_by_images']:.2%}")
    print(f"结果保存在: {output_dir}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="分析漏检和误检")
    parser.add_argument("--model", type=str, default="runs1/defect/defect_yolo2/weights/last.pt", help="模型权重路径")
    parser.add_argument("--data", type=str, default="clean_dataset/edge3/sliced/data.yaml", help="数据配置文件路径")
    parser.add_argument("--output", type=str, default="runs1/detect/val3", help="输出目录")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU阈值")
    
    args = parser.parse_args()
    
    analyze_dataset(args.model, args.data, args.output, args.iou)

