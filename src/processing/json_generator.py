"""
Генерация JSON-структуры согласно схеме из промпта.
"""

import json
from typing import Dict, List, Optional
from datetime import datetime
import jsonschema
from pathlib import Path


class JSONGenerator:
    """Генератор JSON-структуры для планировки."""
    
    def __init__(self, schema_path: Optional[str] = None):
        self.schema_path = schema_path
        self.schema = None
        
        if schema_path and Path(schema_path).exists():
            with open(schema_path, 'r', encoding='utf-8') as f:
                self.schema = json.load(f)
    
    def generate_meta(
        self,
        input_format: str = "png",
        notes: str = ""
    ) -> Dict:
        """Генерация мета-информации."""
        return {
            "schema_version": "1.0",
            "source_type": "floorplan_image",
            "input_format": input_format,
            "units": "meters",
            "normalized": True,
            "scale": 1.0,
            "notes": notes
        }
    
    def generate_wall(
        self,
        wall_id: str,
        from_point: List[float],
        to_point: List[float],
        thickness: float,
        role: str = "partition",
        floor: int = 1
    ) -> Dict:
        """Генерация описания стены."""
        ui = {
            "can_delete": role != "bearing",
            "highlight_color": "#FF0000" if role == "bearing" else "#888888"
        }
        
        return {
            "id": wall_id,
            "role": role,
            "from": list(from_point),
            "to": list(to_point),
            "thickness": thickness,
            "floor": floor,
            "ui": ui
        }
    
    def generate_opening(
        self,
        opening_id: str,
        opening_type: str,
        wall_id: str,
        position: float,
        width: float,
        swing: Optional[str] = None
    ) -> Dict:
        """Генерация описания проема (дверь/окно)."""
        opening = {
            "id": opening_id,
            "type": opening_type,
            "wall_id": wall_id,
            "position": position,
            "width": width
        }
        
        if swing:
            opening["swing"] = swing
        
        return opening
    
    def generate_room(
        self,
        room_id: str,
        name: str,
        room_type: str,
        polygon: List[List[float]],
        floor: int = 1
    ) -> Dict:
        """Генерация описания комнаты."""
        return {
            "id": room_id,
            "name": name,
            "type": room_type,
            "polygon": polygon,
            "floor": floor
        }
    
    def generate_object(
        self,
        obj_id: str,
        obj_type: str,
        name: str,
        position: List[float],
        size: List[float],
        rotation_deg: float = 0,
        floor: int = 1,
        can_delete: bool = True,
        room_id: Optional[str] = None
    ) -> Dict:
        """Генерация описания объекта интерьера."""
        obj = {
            "id": obj_id,
            "type": obj_type,
            "name": name,
            "position": list(position),
            "rotation_deg": rotation_deg,
            "size": list(size),
            "floor": floor,
            "can_delete": can_delete
        }
        
        if room_id:
            obj["room_id"] = room_id
        
        return obj
    
    def generate_3d_wall(
        self,
        wall_id: str,
        from_point: List[float],
        to_point: List[float],
        height: float,
        thickness: float,
        role: str,
        material: str = "concrete"
    ) -> Dict:
        """Генерация 3D-описания стены."""
        return {
            "id": wall_id,
            "from": list(from_point) + [0.0],
            "to": list(to_point) + [0.0],
            "height": height,
            "thickness": thickness,
            "material": material,
            "role": role
        }
    
    def generate_floor(
        self,
        floor_id: str,
        level: int,
        polygon: List[List[float]],
        height: float,
        material: str = "default_floor"
    ) -> Dict:
        """Генерация описания пола."""
        return {
            "id": floor_id,
            "level": level,
            "polygon": polygon,
            "height": height,
            "material": material
        }
    
    def generate_ceiling(
        self,
        ceiling_id: str,
        level: int,
        height: float,
        polygon: List[List[float]]
    ) -> Dict:
        """Генерация описания потолка."""
        return {
            "id": ceiling_id,
            "level": level,
            "height": height,
            "polygon": polygon
        }
    
    def generate_constraints(
        self,
        bearing_walls: List[Dict],
        warnings: List[str] = None,
        notes: List[str] = None
    ) -> Dict:
        """Генерация ограничений и предупреждений."""
        return {
            "bearing_walls": bearing_walls,
            "warnings": warnings or [],
            "notes_for_user": notes or []
        }
    
    def generate_interaction_examples(self) -> Dict:
        """Генерация примеров команд взаимодействия."""
        return {
            "expected_user_commands_example": [
                {
                    "command": "add_object",
                    "payload": {
                        "type": "bed",
                        "room_id": "room_1",
                        "position": [0.4, 0.4],
                        "rotation_deg": 0
                    }
                },
                {
                    "command": "delete_object",
                    "payload": {
                        "id": "obj_1"
                    }
                }
            ]
        }
    
    def build_complete_json(
        self,
        walls: List[Dict],
        openings: List[Dict],
        rooms: List[Dict],
        objects: List[Dict],
        meta: Optional[Dict] = None,
        geometry3d: Optional[Dict] = None,
        constraints: Optional[Dict] = None,
        interaction: Optional[Dict] = None
    ) -> Dict:
        """Построение полной JSON-структуры."""
        
        # Мета-информация
        if meta is None:
            meta = self.generate_meta()
        
        # 2D геометрия
        geometry2d = {
            "bounds": [0.0, 0.0, 1.0, 1.0],
            "walls": walls,
            "openings": openings,
            "rooms": rooms
        }
        
        # 3D геометрия (если не предоставлена)
        if geometry3d is None:
            geometry3d = {
                "defaults": {
                    "wall_height": 2.7,
                    "floor_thickness": 0.2,
                    "ceiling_thickness": 0.2
                },
                "walls": [],
                "floors": [],
                "ceilings": []
            }
        
        # Ограничения
        if constraints is None:
            bearing_walls = [
                {"wall_id": w["id"], "reason": "Несущая стена, удаление запрещено."}
                for w in walls if w["role"] == "bearing"
            ]
            constraints = self.generate_constraints(
                bearing_walls,
                notes=["Несущие стены выделены красным и не могут быть удалены."]
            )
        
        # Взаимодействие
        if interaction is None:
            interaction = self.generate_interaction_examples()
        
        # Сборка полной структуры
        result = {
            "meta": meta,
            "geometry2d": geometry2d,
            "geometry3d": geometry3d,
            "objects": objects,
            "constraints": constraints,
            "interaction": interaction
        }
        
        # Валидация по схеме, если она есть
        if self.schema:
            try:
                jsonschema.validate(instance=result, schema=self.schema)
            except jsonschema.ValidationError as e:
                print(f"Warning: JSON validation error: {e.message}")
        
        return result
    
    def save_json(self, data: Dict, output_path: str, indent: int = 2):
        """Сохранение JSON в файл."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)

