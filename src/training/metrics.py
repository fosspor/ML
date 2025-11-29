"""
Метрики для оценки моделей.
"""

import torch
import numpy as np
from typing import Dict


def calculate_iou(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int) -> Dict[str, float]:
    """
    Вычисление IoU (Intersection over Union) для каждого класса.
    
    Args:
        predictions: [B, num_classes, H, W] - логиты
        targets: [B, H, W] - истинные классы
    
    Returns:
        Словарь с IoU для каждого класса и mean IoU
    """
    # Получение предсказанных классов
    pred_classes = torch.argmax(predictions, dim=1)  # [B, H, W]
    
    ious = {}
    for c in range(num_classes):
        pred_c = (pred_classes == c)
        target_c = (targets == c)
        
        intersection = (pred_c & target_c).sum().float()
        union = (pred_c | target_c).sum().float()
        
        if union > 0:
            iou = intersection / union
            ious[f'class_{c}'] = iou.item()
        else:
            ious[f'class_{c}'] = 0.0
    
    # Mean IoU
    mean_iou = sum(ious.values()) / len(ious)
    ious['mean_iou'] = mean_iou
    
    return ious


def calculate_pixel_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Вычисление точности на уровне пикселей.
    
    Args:
        predictions: [B, num_classes, H, W] - логиты
        targets: [B, H, W] - истинные классы
    
    Returns:
        Точность (0-1)
    """
    pred_classes = torch.argmax(predictions, dim=1)
    correct = (pred_classes == targets).sum().float()
    total = targets.numel()
    
    return (correct / total).item()


def calculate_class_accuracy(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int) -> Dict[str, float]:
    """
    Вычисление точности для каждого класса.
    
    Args:
        predictions: [B, num_classes, H, W] - логиты
        targets: [B, H, W] - истинные классы
    
    Returns:
        Словарь с точностью для каждого класса
    """
    pred_classes = torch.argmax(predictions, dim=1)
    
    accuracies = {}
    for c in range(num_classes):
        mask = (targets == c)
        if mask.sum() > 0:
            correct = ((pred_classes == c) & mask).sum().float()
            total = mask.sum().float()
            accuracies[f'class_{c}'] = (correct / total).item()
        else:
            accuracies[f'class_{c}'] = 0.0
    
    return accuracies


def calculate_metrics(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int) -> Dict[str, float]:
    """
    Вычисление всех метрик.
    
    Returns:
        Словарь со всеми метриками
    """
    metrics = {}
    
    # Pixel accuracy
    metrics['pixel_accuracy'] = calculate_pixel_accuracy(predictions, targets)
    
    # Class accuracy
    class_acc = calculate_class_accuracy(predictions, targets, num_classes)
    metrics.update(class_acc)
    
    # IoU
    ious = calculate_iou(predictions, targets, num_classes)
    metrics.update(ious)
    
    return metrics

