#!/usr/bin/env python3
"""
Скрипт для поиска и отображения информации о доступных датасетах.
"""

import json
from pathlib import Path

DATASETS_INFO = {
    "CubiCasa5K": {
        "size": "~5,000 планировок",
        "format": "Изображения + векторные аннотации",
        "github": "https://github.com/CubiCasa/CubiCasa5k",
        "license": "CC BY 4.0",
        "quality": "⭐⭐⭐⭐⭐",
        "features": ["Стены", "Комнаты", "Двери", "Окна", "Мебель"],
        "download_script": "scripts/download_cubicasa5k.sh"
    },
    "RPLAN": {
        "size": "~80,000 планировок",
        "format": "Векторные данные",
        "github": "https://github.com/art-programmer/FloorplanTransformation",
        "license": "Research use",
        "quality": "⭐⭐⭐⭐",
        "features": ["Стены", "Комнаты", "Векторные представления"],
        "download_script": "scripts/download_rplan.sh"
    },
    "House-GAN++": {
        "size": "~117,000 планировок",
        "format": "Векторные данные",
        "github": "https://github.com/lsun/HouseGAN",
        "license": "Research use",
        "quality": "⭐⭐⭐",
        "features": ["Генерация планировок", "Векторные представления"],
        "download_script": None
    },
    "FloorNet": {
        "size": "~1,000+ планировок",
        "format": "3D реконструкция",
        "github": "https://github.com/art-programmer/FloorNet",
        "license": "Research use",
        "quality": "⭐⭐⭐⭐",
        "features": ["3D реконструкция", "Детальные аннотации"],
        "download_script": None
    }
}

def print_datasets():
    """Вывод информации о датасетах."""
    print("=" * 70)
    print("Доступные датасеты для обучения моделей анализа планировок")
    print("=" * 70)
    print()
    
    for name, info in DATASETS_INFO.items():
        print(f"📦 {name}")
        print(f"   Размер: {info['size']}")
        print(f"   Формат: {info['format']}")
        print(f"   Качество: {info['quality']}")
        print(f"   Лицензия: {info['license']}")
        print(f"   GitHub: {info['github']}")
        print(f"   Особенности: {', '.join(info['features'])}")
        if info['download_script']:
            print(f"   Скрипт загрузки: {info['download_script']}")
        print()
    
    print("=" * 70)
    print("Рекомендации:")
    print("  🏆 Лучший выбор: CubiCasa5K (высокое качество, хорошая документация)")
    print("  📊 Для больших объемов: RPLAN (80K планировок)")
    print("=" * 70)

def check_local_datasets():
    """Проверка наличия локальных датасетов."""
    datasets_dir = Path("data/datasets")
    
    if not datasets_dir.exists():
        print("\n⚠️  Папка data/datasets не найдена")
        return
    
    print("\n📁 Локальные датасеты:")
    found = False
    
    for dataset_name in DATASETS_INFO.keys():
        dataset_path = datasets_dir / dataset_name.lower()
        if dataset_path.exists():
            print(f"   ✓ {dataset_name}: {dataset_path}")
            found = True
    
    if not found:
        print("   ⚠️  Локальные датасеты не найдены")
        print("   💡 Используйте скрипты загрузки из scripts/")

if __name__ == "__main__":
    print_datasets()
    check_local_datasets()
    
    print("\n📥 Для загрузки датасета выполните:")
    print("   bash scripts/download_cubicasa5k.sh  # Для CubiCasa5K")
    print("   bash scripts/download_rplan.sh        # Для RPLAN")

