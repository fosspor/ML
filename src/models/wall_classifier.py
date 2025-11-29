"""
Модель для классификации стен на несущие (bearing) и перегородки (partition).
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
import numpy as np


class WallClassifier(nn.Module):
    """
    Классификатор для определения типа стены (несущая/перегородка).
    Использует признаки: толщина, позиция, длина, контекст.
    """
    
    def __init__(self, feature_dim: int = 128):
        super(WallClassifier, self).__init__()
        
        # Извлечение признаков из стены
        self.feature_extractor = nn.Sequential(
            nn.Linear(6, 64),  # толщина, длина, x1, y1, x2, y2
            nn.ReLU(inplace=True),
            nn.Linear(64, feature_dim),
            nn.ReLU(inplace=True)
        )
        
        # Классификатор
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2)  # bearing или partition
        )
        
    def forward(self, wall_features: torch.Tensor) -> torch.Tensor:
        """
        Классификация стены.
        
        Args:
            wall_features: [B, 6] - толщина, длина, x1, y1, x2, y2
            
        Returns:
            Логиты [B, 2] - [bearing, partition]
        """
        features = self.feature_extractor(wall_features)
        logits = self.classifier(features)
        return logits
    
    def predict_role(self, thickness: float, length: float, 
                    from_point: Tuple[float, float], 
                    to_point: Tuple[float, float],
                    is_exterior: bool = False) -> str:
        """
        Предсказание роли стены на основе эвристик и модели.
        
        Args:
            thickness: Толщина стены в метрах
            length: Длина стены в метрах
            from_point: Начальная точка (x, y)
            to_point: Конечная точка (x, y)
            is_exterior: Является ли стена внешней
            
        Returns:
            "bearing" или "partition"
        """
        # Эвристики из промпта
        if is_exterior:
            return "bearing"
        
        if thickness >= 0.2:  # Толстые стены чаще несущие
            return "bearing"
        
        if thickness < 0.15:  # Тонкие стены - перегородки
            return "partition"
        
        # Если неопределенно, используем модель
        self.eval()
        with torch.no_grad():
            features = torch.tensor([
                [thickness, length, from_point[0], from_point[1], 
                 to_point[0], to_point[1]]
            ], dtype=torch.float32)
            
            logits = self.forward(features)
            probs = torch.softmax(logits, dim=1)
            role_idx = torch.argmax(probs, dim=1).item()
            
            return "bearing" if role_idx == 0 else "partition"

