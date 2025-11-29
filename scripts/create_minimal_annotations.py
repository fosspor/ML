#!/usr/bin/env python3
"""
Создание минимальных JSON аннотаций для тестирования обучения.
Создает пустые аннотации для всех изображений.
"""

import json
from pathlib import Path

def create_minimal_json(image_path: Path, output_path: Path):
    """Создание минимального JSON для изображения."""
    minimal_annotation = {
        "geometry2d": {
            "walls": [],
            "rooms": []
        }
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(minimal_annotation, f, indent=2)
    
    return output_path

def main():
    train_images_dir = Path("data/train/images")
    train_annotations_dir = Path("data/train/annotations")
    train_annotations_dir.mkdir(parents=True, exist_ok=True)
    
    val_images_dir = Path("data/val/images")
    val_annotations_dir = Path("data/val/annotations")
    val_annotations_dir.mkdir(parents=True, exist_ok=True)
    
    # Поиск изображений
    image_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    train_images = []
    val_images = []
    
    for ext in image_extensions:
        train_images.extend(train_images_dir.glob(f"*{ext}"))
        val_images.extend(val_images_dir.glob(f"*{ext}"))
    
    print(f"Создание минимальных JSON аннотаций...")
    print(f"Train изображений: {len(train_images)}")
    print(f"Val изображений: {len(val_images)}")
    
    created = 0
    for img_path in train_images:
        json_path = train_annotations_dir / f"{img_path.stem}.json"
        if not json_path.exists():
            create_minimal_json(img_path, json_path)
            created += 1
    
    for img_path in val_images:
        json_path = val_annotations_dir / f"{img_path.stem}.json"
        if not json_path.exists():
            create_minimal_json(img_path, json_path)
            created += 1
    
    print(f"✓ Создано {created} JSON файлов")
    print("\n⚠️  ВНИМАНИЕ: Это пустые аннотации (без стен и комнат)")
    print("   Для реального обучения нужны правильные JSON с разметкой!")
    print("   См. JSON_ANNOTATION_GUIDE.md для формата")

if __name__ == "__main__":
    main()

