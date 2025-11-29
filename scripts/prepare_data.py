#!/usr/bin/env python3
"""
Скрипт для подготовки данных: разделение на train/val/test.
"""

import argparse
import shutil
from pathlib import Path
import random
from typing import List


def split_data(
    source_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Разделение данных на train/val/test.
    
    Args:
        source_dir: Директория с исходными изображениями
        train_ratio: Доля для обучения (по умолчанию 0.8)
        val_ratio: Доля для валидации (по умолчанию 0.1)
        test_ratio: Доля для тестирования (по умолчанию 0.1)
        seed: Seed для воспроизводимости
    """
    source_path = Path(source_dir)
    
    if not source_path.exists():
        print(f"❌ Директория не найдена: {source_dir}")
        return
    
    # Поиск изображений
    image_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(source_path.glob(f"*{ext}")))
    
    if len(image_files) == 0:
        print(f"❌ Изображения не найдены в {source_dir}")
        print("   Поддерживаемые форматы: PNG, JPG, JPEG")
        return
    
    print(f"✓ Найдено {len(image_files)} изображений")
    
    # Проверка соотношения
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 0.01:
        print(f"⚠️  Сумма соотношений не равна 1.0 ({total_ratio}), нормализую...")
        train_ratio /= total_ratio
        val_ratio /= total_ratio
        test_ratio /= total_ratio
    
    # Перемешивание
    random.seed(seed)
    random.shuffle(image_files)
    
    # Разделение
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    
    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]
    
    print(f"\nРазделение:")
    print(f"  Train: {n_train} ({train_ratio*100:.1f}%)")
    print(f"  Val:   {n_val} ({val_ratio*100:.1f}%)")
    print(f"  Test:  {n_test} ({test_ratio*100:.1f}%)")
    
    # Создание структуры
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    # Копирование файлов
    for split_name, files in splits.items():
        images_dir = data_dir / split_name / "images"
        annotations_dir = data_dir / split_name / "annotations"
        
        images_dir.mkdir(parents=True, exist_ok=True)
        annotations_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nКопирование {split_name}...")
        for img_file in files:
            # Копирование изображения
            dest_img = images_dir / img_file.name
            shutil.copy2(img_file, dest_img)
            
            # Проверка наличия аннотации
            annotation_name = img_file.stem + ".json"
            source_annotation = source_path / annotation_name
            if source_annotation.exists():
                dest_annotation = annotations_dir / annotation_name
                shutil.copy2(source_annotation, dest_annotation)
            else:
                print(f"  ⚠️  Аннотация не найдена: {annotation_name}")
        
        print(f"  ✓ Скопировано {len(files)} файлов в {images_dir}")
    
    print("\n" + "="*60)
    print("✓ Подготовка данных завершена!")
    print("="*60)
    print("\nСтруктура:")
    print("data/")
    print("├── train/images/     ← Изображения для обучения")
    print("├── train/annotations/ ← JSON аннотации")
    print("├── val/images/       ← Изображения для валидации")
    print("├── val/annotations/   ← JSON аннотации")
    print("├── test/images/      ← Изображения для тестирования")
    print("└── test/annotations/  ← JSON аннотации")
    print("\nТеперь можно запускать обучение:")
    print("  python train.py --config config.yaml --device mps")


def main():
    parser = argparse.ArgumentParser(description='Подготовка данных для обучения')
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Директория с исходными изображениями и аннотациями'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='Доля данных для обучения (по умолчанию: 0.8)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.1,
        help='Доля данных для валидации (по умолчанию: 0.1)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='Доля данных для тестирования (по умолчанию: 0.1)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Seed для воспроизводимости (по умолчанию: 42)'
    )
    
    args = parser.parse_args()
    
    split_data(
        args.source,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed
    )


if __name__ == "__main__":
    main()

