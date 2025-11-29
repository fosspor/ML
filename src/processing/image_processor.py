"""
Обработка изображений планировок: загрузка, предобработка, аугментация.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Dict
import torch
from torchvision import transforms


class ImageProcessor:
    """Класс для обработки изображений планировок."""
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (1024, 1024),
        normalize: bool = True
    ):
        self.target_size = target_size
        self.normalize = normalize
        
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Загрузка изображения.
        
        Args:
            image_path: Путь к изображению
            
        Returns:
            Изображение в формате numpy array [H, W, 3]
        """
        if image_path.endswith('.pdf'):
            # Для PDF нужна дополнительная обработка
            raise NotImplementedError("PDF processing not implemented yet")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Конвертация BGR -> RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Предобработка изображения для модели.
        
        Args:
            image: Изображение [H, W, 3]
            
        Returns:
            Тензор [1, 3, H, W]
        """
        # Изменение размера
        image_resized = cv2.resize(image, self.target_size)
        
        # Нормализация
        if self.normalize:
            image_normalized = image_resized.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image_normalized = (image_normalized - mean) / std
        else:
            image_normalized = image_resized.astype(np.float32) / 255.0
        
        # Конвертация в тензор и добавление batch dimension
        image_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)
        
        return image_tensor
    
    def detect_walls(self, image: np.ndarray) -> np.ndarray:
        """
        Детекция стен на изображении (упрощенная версия через обработку изображения).
        
        Args:
            image: Изображение планировки
            
        Returns:
            Маска стен
        """
        # Конвертация в grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Бинаризация
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Морфологические операции для очистки
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    def extract_wall_lines(self, wall_mask: np.ndarray) -> list:
        """
        Извлечение линий стен из маски.
        
        Args:
            wall_mask: Бинарная маска стен
            
        Returns:
            Список линий [(x1, y1, x2, y2), ...]
        """
        # Использование HoughLines для детекции линий
        lines = cv2.HoughLinesP(
            wall_mask, 
            rho=1, 
            theta=np.pi/180, 
            threshold=100,
            minLineLength=50,
            maxLineGap=10
        )
        
        if lines is None:
            return []
        
        return lines.tolist()

