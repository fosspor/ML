"""
Нормализация геометрии в координаты от 0 до 1.
"""

import numpy as np
from typing import List, Tuple, Dict
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union


class GeometryNormalizer:
    """Класс для нормализации координат в диапазон [0, 1]."""
    
    def __init__(self):
        self.bounds = None
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
    
    def fit(self, points: List[Tuple[float, float]]):
        """
        Вычисление параметров нормализации на основе всех точек.
        
        Args:
            points: Список всех точек сцены [(x, y), ...]
        """
        if not points:
            self.bounds = [0.0, 0.0, 1.0, 1.0]
            return
        
        points_array = np.array(points)
        min_x, min_y = points_array.min(axis=0)
        max_x, max_y = points_array.max(axis=0)
        
        self.bounds = [min_x, min_y, max_x, max_y]
        
        # Вычисление масштаба
        width = max_x - min_x
        height = max_y - min_y
        
        if width > 0:
            self.scale_x = 1.0 / width
        else:
            self.scale_x = 1.0
            
        if height > 0:
            self.scale_y = 1.0 / height
        else:
            self.scale_y = 1.0
        
        self.offset_x = -min_x
        self.offset_y = -min_y
    
    def normalize_point(self, point: Tuple[float, float]) -> Tuple[float, float]:
        """
        Нормализация одной точки.
        
        Args:
            point: Точка (x, y)
            
        Returns:
            Нормализованная точка в диапазоне [0, 1]
        """
        x, y = point
        x_norm = (x + self.offset_x) * self.scale_x
        y_norm = (y + self.offset_y) * self.scale_y
        
        # Ограничение в диапазоне [0, 1]
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        
        return (x_norm, y_norm)
    
    def normalize_polygon(self, polygon: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        Нормализация полигона.
        
        Args:
            polygon: Список точек полигона
            
        Returns:
            Нормализованный полигон
        """
        return [self.normalize_point(p) for p in polygon]
    
    def normalize_wall(self, wall: Dict) -> Dict:
        """
        Нормализация стены.
        
        Args:
            wall: Словарь с ключами 'from' и 'to'
            
        Returns:
            Нормализованная стена
        """
        normalized_wall = wall.copy()
        normalized_wall['from'] = self.normalize_point(tuple(wall['from']))
        normalized_wall['to'] = self.normalize_point(tuple(wall['to']))
        return normalized_wall
    
    def get_normalized_bounds(self) -> List[float]:
        """
        Возвращает нормализованные границы [0, 0, 1, 1].
        
        Returns:
            [0.0, 0.0, 1.0, 1.0]
        """
        return [0.0, 0.0, 1.0, 1.0]

