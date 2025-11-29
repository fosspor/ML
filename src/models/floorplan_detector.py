"""
Модель для детекции элементов планировки: стены, двери, окна, комнаты, мебель
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, List, Tuple, Optional
import numpy as np


class FloorPlanDetector(nn.Module):
    """
    Модель для детекции элементов планировки на изображении.
    Использует архитектуру на основе ResNet с детекторной головой.
    """
    
    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 10,
        pretrained: bool = True
    ):
        super(FloorPlanDetector, self).__init__()
        
        self.num_classes = num_classes
        
        # Бэкбон для извлечения признаков
        if backbone == "resnet50":
            backbone_model = models.resnet50(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(backbone_model.children())[:-2])
            backbone_features = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Детекторная голова (упрощенная версия)
        self.detection_head = nn.Sequential(
            nn.Conv2d(backbone_features, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Предсказание классов и координат
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)
        self.regressor = nn.Conv2d(256, 4, kernel_size=1)  # bbox: x, y, w, h
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass модели.
        
        Args:
            x: Входное изображение [B, 3, H, W]
            
        Returns:
            Словарь с предсказаниями:
            - 'classes': [B, num_classes, H', W']
            - 'boxes': [B, 4, H', W']
        """
        features = self.backbone(x)
        det_features = self.detection_head(features)
        
        classes = self.classifier(det_features)
        boxes = self.regressor(det_features)
        
        return {
            'classes': classes,
            'boxes': boxes
        }


class WallSegmenter(nn.Module):
    """
    Сегментационная модель для выделения стен и их толщины.
    """
    
    def __init__(self, backbone: str = "resnet50", pretrained: bool = True):
        super(WallSegmenter, self).__init__()
        
        if backbone == "resnet50":
            backbone_model = models.resnet50(pretrained=pretrained)
            self.encoder = nn.Sequential(*list(backbone_model.children())[:-2])
            encoder_features = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Декодер для сегментации (upsampling до исходного размера)
        # ResNet50 encoder делает downsampling в 32 раза, нужно вернуть обратно
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(encoder_features, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=1)  # 3 класса: фон, стена, несущая стена
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для сегментации стен.
        
        Args:
            x: Входное изображение [B, 3, H, W]
            
        Returns:
            Сегментационная маска [B, 3, H, W]
        """
        features = self.encoder(x)
        mask = self.decoder(features)
        return mask


class RoomSegmenter(nn.Module):
    """
    Сегментационная модель для выделения комнат.
    """
    
    def __init__(self, backbone: str = "resnet50", num_room_types: int = 6, pretrained: bool = True):
        super(RoomSegmenter, self).__init__()
        
        self.num_room_types = num_room_types
        
        if backbone == "resnet50":
            backbone_model = models.resnet50(pretrained=pretrained)
            self.encoder = nn.Sequential(*list(backbone_model.children())[:-2])
            encoder_features = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Декодер (upsampling до исходного размера)
        # ResNet50 encoder делает downsampling в 32 раза, нужно вернуть обратно
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(encoder_features, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_room_types + 1, kernel_size=1)  # +1 для фона
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для сегментации комнат.
        
        Args:
            x: Входное изображение [B, 3, H, W]
            
        Returns:
            Сегментационная маска комнат [B, num_room_types+1, H, W]
        """
        features = self.encoder(x)
        mask = self.decoder(features)
        
        # Если размер не совпадает, делаем интерполяцию
        if mask.shape[2:] != x.shape[2:]:
            mask = torch.nn.functional.interpolate(
                mask, size=x.shape[2:], mode='bilinear', align_corners=False
            )
        
        return mask

