#!/usr/bin/env python3
"""
Скрипт для автоматического разделения датасета на train/val/test.
Кидает ВСЕ ваши фотки в одну папку, скрипт сам разделит их.
"""

import argparse
import shutil
from pathlib import Path
import random
from typing import List, Tuple


def split_dataset(
    source_images_dir: str,
    source_annotations_dir: str = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    seed: int = 42
):
    """
    Разделение датасета на train/val/test.
    
    Args:
        source_images_dir: Папка со ВСЕМИ изображениями
        source_annotations_dir: Папка со ВСЕМИ JSON аннотациями (опционально)
        train_ratio: Доля для обучения
        val_ratio: Доля для валидации
        test_ratio: Доля для тестирования
        seed: Seed для воспроизводимости
    """
    source_img_path = Path(source_images_dir)
    
    if not source_img_path.exists():
        print(f"❌ Папка не найдена: {source_images_dir}")
        print("\nСоздайте папку и закиньте туда ВСЕ ваши PNG/JPEG файлы")
        return
    
    # Поиск изображений
    image_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(source_img_path.glob(f"*{ext}")))
    
    if len(image_files) == 0:
        print(f"❌ Изображения не найдены в {source_images_dir}")
        print("   Поддерживаемые форматы: PNG, JPG, JPEG")
        return
    
    print(f"✓ Найдено {len(image_files)} изображений")
    
    # Поиск аннотаций
    if source_annotations_dir:
        source_ann_path = Path(source_annotations_dir)
        if not source_ann_path.exists():
            print(f"⚠️  Папка с аннотациями не найдена: {source_annotations_dir}")
            source_ann_path = None
    else:
        # Ищем аннотации в той же папке
        source_ann_path = source_img_path
    
    # Проверка соотношения
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 0.01:
        print(f"⚠️  Сумма соотношений не равна 1.0 ({total_ratio:.2f}), нормализую...")
        train_ratio /= total_ratio
        val_ratio /= total_ratio
        test_ratio /= total_ratio
    
    # Перемешивание с фиксированным seed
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
    
    print(f"\n📊 Разделение:")
    print(f"  Train: {n_train} файлов ({train_ratio*100:.1f}%)")
    print(f"  Val:   {n_val} файлов ({val_ratio*100:.1f}%)")
    print(f"  Test:  {n_test} файлов ({test_ratio*100:.1f}%)")
    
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
        
        print(f"\n📁 Копирование {split_name}...")
        copied_imgs = 0
        copied_anns = 0
        
        for img_file in files:
            # Копирование изображения
            dest_img = images_dir / img_file.name
            shutil.copy2(img_file, dest_img)
            copied_imgs += 1
            
            # Поиск и копирование аннотации
            annotation_name = img_file.stem + ".json"
            
            # Ищем в указанной папке или рядом с изображением
            source_annotation = None
            if source_ann_path:
                source_annotation = source_ann_path / annotation_name
                if not source_annotation.exists():
                    source_annotation = img_file.parent / annotation_name
            
            if source_annotation and source_annotation.exists():
                dest_annotation = annotations_dir / annotation_name
                shutil.copy2(source_annotation, dest_annotation)
                copied_anns += 1
        
        print(f"  ✓ Изображений: {copied_imgs}")
        print(f"  ✓ Аннотаций: {copied_anns}")
        if copied_anns < copied_imgs:
            print(f"  ⚠️  {copied_imgs - copied_anns} изображений без аннотаций")
    
    print("\n" + "="*60)
    print("✅ Разделение завершено!")
    print("="*60)
    print("\n📂 Структура:")
    print("data/")
    print("├── train/images/     ← РАЗНЫЕ изображения для обучения")
    print("├── train/annotations/")
    print("├── val/images/       ← РАЗНЫЕ изображения для валидации")
    print("├── val/annotations/")
    print("├── test/images/      ← РАЗНЫЕ изображения для тестирования")
    print("└── test/annotations/")
    print("\n🚀 Теперь можно запускать обучение:")
    print("  python train.py --config config.yaml --device mps")


def main():
    parser = argparse.ArgumentParser(
        description='Автоматическое разделение датасета на train/val/test',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:

1. Все файлы в одной папке:
   python scripts/split_dataset.py --source /path/to/all/images

2. Изображения и аннотации в разных папках:
   python scripts/split_dataset.py \\
     --source /path/to/images \\
     --annotations /path/to/annotations

3. Кастомное разделение (80/15/5):
   python scripts/split_dataset.py \\
     --source /path/to/images \\
     --train-ratio 0.8 \\
     --val-ratio 0.15 \\
     --test-ratio 0.05
        """
    )
    
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Папка со ВСЕМИ вашими PNG/JPEG изображениями'
    )
    parser.add_argument(
        '--annotations',
        type=str,
        default=None,
        help='Папка со JSON аннотациями (если в другой папке)'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='Доля для обучения (по умолчанию: 0.8)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.15,
        help='Доля для валидации (по умолчанию: 0.15)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.05,
        help='Доля для тестирования (по умолчанию: 0.05)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Seed для воспроизводимости (по умолчанию: 42)'
    )
    
    args = parser.parse_args()
    
    split_dataset(
        args.source,
        args.annotations,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed
    )


if __name__ == "__main__":
    main()

