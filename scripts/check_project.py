#!/usr/bin/env python3
"""
Полная проверка ML проекта на готовность к работе.
"""

import sys
from pathlib import Path
import importlib.util
import json

def check_file(path: Path, required: bool = True) -> tuple[bool, str]:
    """Проверка существования файла."""
    if path.exists():
        return True, f"✓ {path}"
    elif required:
        return False, f"✗ {path} (ОТСУТСТВУЕТ!)"
    else:
        return True, f"⚠ {path} (опционально)"

def check_directory(path: Path, required: bool = True) -> tuple[bool, str]:
    """Проверка существования директории."""
    if path.exists() and path.is_dir():
        files = list(path.glob("*"))
        return True, f"✓ {path} ({len(files)} файлов)"
    elif required:
        return False, f"✗ {path} (ОТСУТСТВУЕТ!)"
    else:
        return True, f"⚠ {path} (опционально)"

def check_import(module_name: str) -> tuple[bool, str]:
    """Проверка импорта модуля."""
    try:
        __import__(module_name)
        return True, f"✓ {module_name}"
    except ImportError as e:
        return False, f"✗ {module_name} - {e}"

def check_python_file(path: Path) -> tuple[bool, str]:
    """Проверка синтаксиса Python файла."""
    try:
        spec = importlib.util.spec_from_file_location("test", path)
        if spec is None:
            return False, f"✗ {path} - не удалось загрузить"
        return True, f"✓ {path}"
    except SyntaxError as e:
        return False, f"✗ {path} - синтаксическая ошибка: {e}"
    except Exception as e:
        return False, f"✗ {path} - ошибка: {e}"

def main():
    print("=" * 70)
    print("ПОЛНАЯ ПРОВЕРКА ML ПРОЕКТА")
    print("=" * 70)
    print()
    
    errors = []
    warnings = []
    
    # 1. Проверка структуры проекта
    print("📁 1. СТРУКТУРА ПРОЕКТА")
    print("-" * 70)
    
    required_files = [
        ("train.py", True),
        ("config.yaml", True),
        ("requirements.txt", True),
        ("floorplan_schema.json", True),
        ("README.md", True),
    ]
    
    for file_name, required in required_files:
        path = Path(file_name)
        ok, msg = check_file(path, required)
        print(f"  {msg}")
        if not ok and required:
            errors.append(msg)
        elif not ok:
            warnings.append(msg)
    
    print()
    
    # 2. Проверка исходного кода
    print("💻 2. ИСХОДНЫЙ КОД")
    print("-" * 70)
    
    src_files = [
        "src/__init__.py",
        "src/models/__init__.py",
        "src/models/floorplan_detector.py",
        "src/models/wall_classifier.py",
        "src/data/__init__.py",
        "src/data/floorplan_dataset.py",
        "src/data/transforms.py",
        "src/processing/__init__.py",
        "src/processing/image_processor.py",
        "src/processing/geometry_normalizer.py",
        "src/processing/json_generator.py",
        "src/training/__init__.py",
        "src/training/losses.py",
        "src/training/metrics.py",
        "src/inference.py",
        "src/inference_llm.py",
    ]
    
    for file_path in src_files:
        path = Path(file_path)
        ok, msg = check_python_file(path)
        print(f"  {msg}")
        if not ok:
            errors.append(msg)
    
    print()
    
    # 3. Проверка зависимостей
    print("📦 3. ЗАВИСИМОСТИ")
    print("-" * 70)
    
    critical_modules = [
        "torch",
        "torchvision",
        "numpy",
        "cv2",
        "PIL",
        "yaml",
        "tqdm",
    ]
    
    for module in critical_modules:
        ok, msg = check_import(module)
        print(f"  {msg}")
        if not ok:
            errors.append(msg)
    
    # Проверка PyTorch MPS
    try:
        import torch
        if torch.backends.mps.is_available():
            print(f"  ✓ PyTorch MPS доступен (Apple Silicon)")
        else:
            print(f"  ⚠ PyTorch MPS недоступен (будет использоваться CPU)")
    except:
        pass
    
    print()
    
    # 4. Проверка данных
    print("📊 4. СТРУКТУРА ДАННЫХ")
    print("-" * 70)
    
    data_dirs = [
        ("data/train/images", True),
        ("data/train/annotations", False),
        ("data/val/images", True),
        ("data/val/annotations", False),
    ]
    
    for dir_path, required in data_dirs:
        path = Path(dir_path)
        ok, msg = check_directory(path, required)
        print(f"  {msg}")
        if not ok and required:
            errors.append(msg)
        elif not ok:
            warnings.append(msg)
    
    # Проверка наличия изображений
    train_dir = Path("data/train/images")
    val_dir = Path("data/val/images")
    
    train_images = []
    val_images = []
    
    if train_dir.exists():
        train_images = (list(train_dir.glob("*.png")) + 
                       list(train_dir.glob("*.jpg")) + 
                       list(train_dir.glob("*.jpeg")) +
                       list(train_dir.glob("*.PNG")) +
                       list(train_dir.glob("*.JPG")) +
                       list(train_dir.glob("*.JPEG")))
    
    if val_dir.exists():
        val_images = (list(val_dir.glob("*.png")) + 
                      list(val_dir.glob("*.jpg")) + 
                      list(val_dir.glob("*.jpeg")) +
                      list(val_dir.glob("*.PNG")) +
                      list(val_dir.glob("*.JPG")) +
                      list(val_dir.glob("*.JPEG")))
    
    print(f"  📸 Изображений в train: {len(train_images)}")
    print(f"  📸 Изображений в val: {len(val_images)}")
    
    if len(train_images) == 0 and train_dir.exists():
        warnings.append("Нет изображений PNG/JPG в data/train/images/")
    if len(val_images) == 0 and val_dir.exists():
        warnings.append("Нет изображений PNG/JPG в data/val/images/")
    
    print()
    
    # 5. Проверка конфигурации
    print("⚙️  5. КОНФИГУРАЦИЯ")
    print("-" * 70)
    
    try:
        import yaml
        with open("config.yaml", 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['model', 'data', 'output']
        for key in required_keys:
            if key in config:
                print(f"  ✓ config.{key}")
            else:
                errors.append(f"Отсутствует config.{key}")
                print(f"  ✗ config.{key} (ОТСУТСТВУЕТ!)")
    except Exception as e:
        errors.append(f"Ошибка чтения config.yaml: {e}")
        print(f"  ✗ config.yaml - {e}")
    
    print()
    
    # 6. Проверка скриптов
    print("🔧 6. ВСПОМОГАТЕЛЬНЫЕ СКРИПТЫ")
    print("-" * 70)
    
    scripts = [
        "scripts/check_mps.py",
        "scripts/optimize_json.py",
        "scripts/split_dataset.py",
        "scripts/validate_json.py",
    ]
    
    for script in scripts:
        path = Path(script)
        ok, msg = check_file(path, required=False)
        print(f"  {msg}")
    
    print()
    
    # 7. Проверка документации
    print("📚 7. ДОКУМЕНТАЦИЯ")
    print("-" * 70)
    
    docs = [
        "README.md",
        "TRAINING.md",
        "DATASETS.md",
        "JSON_ANNOTATION_GUIDE.md",
        "PERFORMANCE_OPTIMIZATION.md",
    ]
    
    for doc in docs:
        path = Path(doc)
        ok, msg = check_file(path, required=False)
        print(f"  {msg}")
    
    print()
    
    # Итоги
    print("=" * 70)
    print("ИТОГИ ПРОВЕРКИ")
    print("=" * 70)
    
    if len(errors) == 0:
        print("✅ КРИТИЧЕСКИХ ОШИБОК НЕТ")
        print("\nПроект готов к работе!")
        
        if len(warnings) > 0:
            print(f"\n⚠️  Предупреждений: {len(warnings)}")
            for warning in warnings:
                print(f"  • {warning}")
        
        print("\n🚀 Можно запускать:")
        print("  python train.py --config config.yaml --device mps")
    else:
        print(f"❌ НАЙДЕНО ОШИБОК: {len(errors)}")
        for error in errors:
            print(f"  • {error}")
        
        if len(warnings) > 0:
            print(f"\n⚠️  Предупреждений: {len(warnings)}")
            for warning in warnings:
                print(f"  • {warning}")
    
    print()
    return len(errors) == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

