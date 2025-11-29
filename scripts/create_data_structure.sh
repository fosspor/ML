#!/bin/bash
# Скрипт для создания структуры папок для данных

echo "Создание структуры папок для данных..."
echo ""

# Создание основных директорий
mkdir -p data/train/images
mkdir -p data/train/annotations
mkdir -p data/val/images
mkdir -p data/val/annotations
mkdir -p data/test/images
mkdir -p data/test/annotations

echo "✓ Структура создана:"
echo ""
echo "data/"
echo "├── train/"
echo "│   ├── images/          ← Закиньте сюда PNG/JPEG для обучения"
echo "│   └── annotations/     ← Закиньте сюда JSON аннотации"
echo "├── val/"
echo "│   ├── images/          ← Закиньте сюда PNG/JPEG для валидации"
echo "│   └── annotations/     ← Закиньте сюда JSON аннотации"
echo "└── test/"
echo "    ├── images/          ← Закиньте сюда PNG/JPEG для тестирования"
echo "    └── annotations/     ← Закиньте сюда JSON аннотации"
echo ""
echo "📝 Следующие шаги:"
echo "1. Закиньте ваши PNG/JPEG файлы в data/train/images/"
echo "2. Создайте JSON аннотации в data/train/annotations/"
echo "3. Повторите для data/val/ (10-20% данных)"
echo ""
echo "💡 Имена файлов должны совпадать:"
echo "   plan_001.png → plan_001.json"

