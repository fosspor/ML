"""
Основной скрипт для инференса: анализ изображения планировки и генерация JSON.
"""

import argparse
import torch
import numpy as np
from pathlib import Path
import json

from src.models.floorplan_detector import FloorPlanDetector, WallSegmenter, RoomSegmenter
from src.models.wall_classifier import WallClassifier
from src.processing.image_processor import ImageProcessor
from src.processing.geometry_normalizer import GeometryNormalizer
from src.processing.json_generator import JSONGenerator


class FloorPlanAnalyzer:
    """Основной класс для анализа планировок."""
    
    def __init__(
        self,
        model_path: str = None,
        device: str = "cpu",
        schema_path: str = "floorplan_schema.json"
    ):
        self.device = torch.device(device)
        
        # Инициализация моделей
        self.detector = FloorPlanDetector(num_classes=10)
        self.wall_segmenter = WallSegmenter()
        self.room_segmenter = RoomSegmenter()
        self.wall_classifier = WallClassifier()
        
        # Загрузка весов, если есть
        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.detector.load_state_dict(checkpoint['detector_state_dict'])
            self.wall_segmenter.load_state_dict(checkpoint['wall_segmenter_state_dict'])
            self.room_segmenter.load_state_dict(checkpoint['room_segmenter_state_dict'])
        
        self.detector.to(self.device).eval()
        self.wall_segmenter.to(self.device).eval()
        self.room_segmenter.to(self.device).eval()
        
        # Обработчики
        self.image_processor = ImageProcessor()
        self.normalizer = GeometryNormalizer()
        self.json_generator = JSONGenerator(schema_path=schema_path)
    
    def analyze(self, image_path: str) -> dict:
        """
        Анализ изображения планировки и генерация JSON.
        
        Args:
            image_path: Путь к изображению планировки
            
        Returns:
            JSON-структура с описанием планировки
        """
        # Загрузка и предобработка изображения
        image = self.image_processor.load_image(image_path)
        image_tensor = self.image_processor.preprocess(image).to(self.device)
        
        # Детекция элементов
        with torch.no_grad():
            # Сегментация стен
            wall_mask = self.wall_segmenter(image_tensor)
            wall_mask_np = wall_mask[0].cpu().numpy().argmax(axis=0)
            
            # Сегментация комнат
            room_mask = self.room_segmenter(image_tensor)
            room_mask_np = room_mask[0].cpu().numpy().argmax(axis=0)
            
            # Детекция объектов
            detections = self.detector(image_tensor)
        
        # Обработка результатов (упрощенная версия)
        walls = self._extract_walls(wall_mask_np, image)
        rooms = self._extract_rooms(room_mask_np, image)
        objects = self._extract_objects(detections, image)
        
        # Нормализация координат
        all_points = []
        for wall in walls:
            all_points.append(wall['from'])
            all_points.append(wall['to'])
        for room in rooms:
            all_points.extend(room['polygon'])
        
        self.normalizer.fit(all_points)
        
        # Нормализация всех элементов
        normalized_walls = [self.normalizer.normalize_wall(w) for w in walls]
        normalized_rooms = [
            {
                **room,
                'polygon': self.normalizer.normalize_polygon(room['polygon'])
            }
            for room in rooms
        ]
        
        # Генерация JSON
        result = self.json_generator.build_complete_json(
            walls=normalized_walls,
            openings=[],  # TODO: детекция проемов
            rooms=normalized_rooms,
            objects=objects
        )
        
        return result
    
    def _extract_walls(self, wall_mask: np.ndarray, original_image) -> list:
        """Извлечение стен из маски (упрощенная версия)."""
        # Здесь должна быть более сложная логика
        # Пока возвращаем пустой список или пример
        return []
    
    def _extract_rooms(self, room_mask: np.ndarray, original_image) -> list:
        """Извлечение комнат из маски (упрощенная версия)."""
        return []
    
    def _extract_objects(self, detections: dict, original_image) -> list:
        """Извлечение объектов из детекций (упрощенная версия)."""
        return []


def main():
    parser = argparse.ArgumentParser(description='Анализ планировки квартиры')
    parser.add_argument('--image', type=str, required=True, help='Путь к изображению планировки')
    parser.add_argument('--model', type=str, default=None, help='Путь к модели')
    parser.add_argument('--output', type=str, default='output.json', help='Путь для сохранения JSON')
    parser.add_argument('--device', type=str, default=None, 
                       help='Устройство (cpu/cuda). По умолчанию: автоматический выбор (CUDA приоритет)')
    parser.add_argument('--schema', type=str, default='floorplan_schema.json', help='Путь к JSON-схеме')
    
    args = parser.parse_args()
    
    # Автоматический выбор устройства (приоритет CUDA)
    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda"
            print(f"✓ Используется CUDA GPU: {torch.cuda.get_device_name(0)}")
        else:
            args.device = "cpu"
            print("⚠ Используется CPU (CUDA недоступен)")
    
    # Инициализация анализатора
    analyzer = FloorPlanAnalyzer(
        model_path=args.model,
        device=args.device,
        schema_path=args.schema
    )
    
    # Анализ
    print(f"Анализ изображения: {args.image}")
    result = analyzer.analyze(args.image)
    
    # Сохранение результата
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"Результат сохранен в: {args.output}")


if __name__ == "__main__":
    main()

