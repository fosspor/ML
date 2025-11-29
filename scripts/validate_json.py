#!/usr/bin/env python3
"""
Скрипт для проверки JSON аннотаций.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List


def validate_wall(wall: Dict) -> List[str]:
    """Валидация стены."""
    errors = []
    
    required_fields = ['id', 'from', 'to', 'role']
    for field in required_fields:
        if field not in wall:
            errors.append(f"Стена {wall.get('id', 'unknown')}: отсутствует поле '{field}'")
    
    if 'from' in wall:
        from_point = wall['from']
        if not isinstance(from_point, list) or len(from_point) != 2:
            errors.append(f"Стена {wall.get('id')}: 'from' должен быть [x, y]")
        elif not (0 <= from_point[0] <= 1 and 0 <= from_point[1] <= 1):
            errors.append(f"Стена {wall.get('id')}: 'from' должен быть в диапазоне [0, 1]")
    
    if 'to' in wall:
        to_point = wall['to']
        if not isinstance(to_point, list) or len(to_point) != 2:
            errors.append(f"Стена {wall.get('id')}: 'to' должен быть [x, y]")
        elif not (0 <= to_point[0] <= 1 and 0 <= to_point[1] <= 1):
            errors.append(f"Стена {wall.get('id')}: 'to' должен быть в диапазоне [0, 1]")
    
    if 'role' in wall:
        if wall['role'] not in ['bearing', 'partition']:
            errors.append(f"Стена {wall.get('id')}: 'role' должен быть 'bearing' или 'partition'")
    
    return errors


def validate_room(room: Dict) -> List[str]:
    """Валидация комнаты."""
    errors = []
    
    required_fields = ['id', 'type', 'polygon']
    for field in required_fields:
        if field not in room:
            errors.append(f"Комната {room.get('id', 'unknown')}: отсутствует поле '{field}'")
    
    if 'type' in room:
        valid_types = ['living_room', 'bedroom', 'kitchen', 'bathroom', 'hallway', 'other']
        if room['type'] not in valid_types:
            errors.append(f"Комната {room.get('id')}: 'type' должен быть одним из {valid_types}")
    
    if 'polygon' in room:
        polygon = room['polygon']
        if not isinstance(polygon, list):
            errors.append(f"Комната {room.get('id')}: 'polygon' должен быть массивом")
        elif len(polygon) < 3:
            errors.append(f"Комната {room.get('id')}: 'polygon' должен содержать минимум 3 точки")
        else:
            for i, point in enumerate(polygon):
                if not isinstance(point, list) or len(point) != 2:
                    errors.append(f"Комната {room.get('id')}: точка {i} должна быть [x, y]")
                elif not (0 <= point[0] <= 1 and 0 <= point[1] <= 1):
                    errors.append(f"Комната {room.get('id')}: точка {i} должна быть в диапазоне [0, 1]")
    
    return errors


def validate_json_file(json_path: Path) -> tuple[bool, List[str]]:
    """Валидация JSON файла."""
    errors = []
    
    # Проверка существования файла
    if not json_path.exists():
        return False, [f"Файл не найден: {json_path}"]
    
    # Парсинг JSON
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"Ошибка парсинга JSON: {e}"]
    except Exception as e:
        return False, [f"Ошибка чтения файла: {e}"]
    
    # Проверка структуры
    if 'geometry2d' not in data:
        errors.append("Отсутствует 'geometry2d'")
        return len(errors) == 0, errors
    
    geometry2d = data['geometry2d']
    
    # Валидация стен
    if 'walls' in geometry2d:
        walls = geometry2d['walls']
        if not isinstance(walls, list):
            errors.append("'walls' должен быть массивом")
        else:
            for wall in walls:
                errors.extend(validate_wall(wall))
    else:
        errors.append("Отсутствует 'walls' (можно оставить пустым массивом)")
    
    # Валидация комнат
    if 'rooms' in geometry2d:
        rooms = geometry2d['rooms']
        if not isinstance(rooms, list):
            errors.append("'rooms' должен быть массивом")
        else:
            for room in rooms:
                errors.extend(validate_room(room))
    else:
        errors.append("Отсутствует 'rooms' (можно оставить пустым массивом)")
    
    return len(errors) == 0, errors


def main():
    if len(sys.argv) < 2:
        print("Использование: python scripts/validate_json.py <путь_к_json>")
        print("Пример: python scripts/validate_json.py data/train/annotations/plan_001.json")
        sys.exit(1)
    
    json_path = Path(sys.argv[1])
    
    print(f"Проверка: {json_path}")
    print("-" * 60)
    
    is_valid, errors = validate_json_file(json_path)
    
    if is_valid:
        print("✅ JSON файл валидный!")
        
        # Показываем статистику
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        walls_count = len(data.get('geometry2d', {}).get('walls', []))
        rooms_count = len(data.get('geometry2d', {}).get('rooms', []))
        
        print(f"\nСтатистика:")
        print(f"  Стены: {walls_count}")
        print(f"  Комнаты: {rooms_count}")
    else:
        print("❌ Найдены ошибки:")
        for error in errors:
            print(f"  • {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

