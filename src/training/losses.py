"""
Функции потерь для обучения моделей.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class SegmentationLoss(nn.Module):
    """Loss для сегментации (стены, комнаты)."""
    
    def __init__(self, num_classes: int, ignore_index: int = 255, weight: torch.Tensor = None):
        super(SegmentationLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        
        if weight is None:
            weight = torch.ones(num_classes)
        self.register_buffer('weight', weight)
        
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index
        )
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: [B, num_classes, H, W]
            targets: [B, H, W] с классами
        """
        return self.criterion(predictions, targets)


class FocalLoss(nn.Module):
    """Focal Loss для решения проблемы дисбаланса классов."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [B, num_classes, H, W] - логиты
            targets: [B, H, W] - классы
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    """Dice Loss для сегментации."""
    
    def __init__(self, num_classes: int, smooth: float = 1e-6):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: [B, num_classes, H, W] - логиты
            targets: [B, H, W] - классы
        """
        # Softmax для получения вероятностей
        probs = F.softmax(predictions, dim=1)
        
        # One-hot encoding для targets
        targets_one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        
        # Вычисление Dice для каждого класса
        dice_scores = []
        for c in range(self.num_classes):
            pred_c = probs[:, c]
            target_c = targets_one_hot[:, c]
            
            intersection = (pred_c * target_c).sum(dim=(1, 2))
            union = pred_c.sum(dim=(1, 2)) + target_c.sum(dim=(1, 2))
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)
        
        dice_tensor = torch.stack(dice_scores, dim=1)
        return 1.0 - dice_tensor.mean()


class CombinedLoss(nn.Module):
    """Комбинированный loss: CrossEntropy + Dice."""
    
    def __init__(self, num_classes: int, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        
        self.ce_loss = SegmentationLoss(num_classes)
        self.dice_loss = DiceLoss(num_classes)
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            predictions: [B, num_classes, H, W]
            targets: [B, H, W]
        """
        ce = self.ce_loss(predictions, targets)
        dice = self.dice_loss(predictions, targets)
        
        total_loss = self.ce_weight * ce + self.dice_weight * dice
        
        return {
            'total': total_loss,
            'ce': ce,
            'dice': dice
        }

