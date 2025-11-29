#!/usr/bin/env python3
"""
Скрипт для оптимизации JSON аннотаций для максимальной производительности ML.
Конвертирует полный формат в оптимизированный компактный формат.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List


def optimize_wall(wall: Dict) -> List:
    """
    Оптимизация стены в компактный формат.
    
    Формат: [from_x, from_y, to_x, to_y, thickness, role_code]
    role_code: 1 = partition, 2 = bearing
    """
    from_point = wall.get('from', [0.0, 0.0])
    to_point = wall.get('to', [0.0, 0.0])
    thickness = wall.get('thickness', 0.1)
    role = wall.get('role', 'partition')
    role_code = 2 if role == 'bearing' else 1
    
    return [
        from_point[0],  # from_x
        from_point[1],  # from_y
        to_point[0],    # to_x
        to_point[1],    # to_y
        thickness,      # thickness
        role_code       # role (1=partition, 2=bearing)
    ]


def optimize_room(room: Dict) -> List:
    """
    Оптимизация комнаты в компактный формат.
    
    Формат: [type_code, flat_polygon_coords]
    type_code: 1=living_room, 2=bedroom, 3=kitchen, 4=bathroom, 5=hallway, 6=other
    flat_polygon_coords: [x1, y1, x2, y2, ...] (плоский массив)
    """
    room_type = room.get('type', 'other')
    polygon = room.get('polygon', [])
    
    type_map = {
        'living_room': 1,
        'bedroom': 2,
        'kitchen': 3,
        'bathroom': 4,
        'hallway': 5,
        'other': 6
    }
    type_code = type_map.get(room_type, 6)
    
    # Преобразование полигона в плоский массив
    flat_coords = []
    for point in polygon:
        flat_coords.extend(point)  # [x, y] -> [x, y, ...]
    
    return [type_code, flat_coords]


def optimize_json(input_json: Dict) -> Dict:
    """
    Оптимизация JSON в компактный формат для ML.
    
    Убирает все лишние поля, оставляет только необходимое для обучения.
    """
    optimized = {}
    
    # Стены
    if 'geometry2d' in input_json and 'walls' in input_json['geometry2d']:
        walls = input_json['geometry2d']['walls']
        optimized['w'] = [optimize_wall(wall) for wall in walls]
    else:
        optimized['w'] = []
    
    # Комнаты
    if 'geometry2d' in input_json and 'rooms' in input_json['geometry2d']:
        rooms = input_json['geometry2d']['rooms']
        optimized['r'] = [optimize_room(room) for room in rooms]
    else:
        optimized['r'] = []
    
    return optimized


def main():
    parser = argparse.ArgumentParser(
        description='Оптимизация JSON аннотаций для максимальной производительности ML'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Входной JSON файл или директория'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Выходной файл/директория (по умолчанию: перезаписать входной)'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Обработать все JSON файлы в директории'
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if args.batch or input_path.is_dir():
        # Пакетная обработка
        json_files = list(input_path.glob("*.json"))
        if not json_files:
            print(f"❌ JSON файлы не найдены в {input_path}")
            return
        
        output_dir = Path(args.output) if args.output else input_path
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Обработка {len(json_files)} файлов...")
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                optimized = optimize_json(data)
                
                output_file = output_dir / json_file.name
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(optimized, f, separators=(',', ':'))  # Без пробелов
                
                # Показываем размеры
                original_size = json_file.stat().st_size
                optimized_size = output_file.stat().st_size
                reduction = (1 - optimized_size / original_size) * 100
                
                print(f"  ✓ {json_file.name}: {original_size} → {optimized_size} bytes ({reduction:.1f}% меньше)")
            except Exception as e:
                print(f"  ✗ {json_file.name}: ошибка - {e}")
        
        print(f"\n✓ Оптимизация завершена! Файлы сохранены в {output_dir}")
    else:
        # Один файл
        if not input_path.exists():
            print(f"❌ Файл не найден: {input_path}")
            return
        
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        optimized = optimize_json(data)
        
        output_path = Path(args.output) if args.output else input_path
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(optimized, f, separators=(',', ':'))  # Без пробелов
        
        original_size = input_path.stat().st_size
        optimized_size = output_path.stat().st_size
        reduction = (1 - optimized_size / original_size) * 100
        
        print(f"✓ Оптимизация завершена!")
        print(f"  Размер: {original_size} → {optimized_size} bytes ({reduction:.1f}% меньше)")
        print(f"  Сохранено: {output_path}")


if __name__ == "__main__":
    main()

