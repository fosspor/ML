#!/bin/bash
# Скрипт для загрузки датасета RPLAN

set -e

DATASET_DIR="data/datasets/rplan"
GITHUB_REPO="https://github.com/art-programmer/FloorplanTransformation"

echo "Загрузка датасета RPLAN..."
echo ""

# Создание директории
mkdir -p "$DATASET_DIR"
cd "$DATASET_DIR"

echo "📋 Информация о датасете:"
echo "   Репозиторий: $GITHUB_REPO"
echo "   Размер: ~80,000 планировок"
echo ""

echo "📥 Клонирование репозитория..."
if git clone "$GITHUB_REPO.git" . 2>/dev/null; then
    echo "✓ Репозиторий клонирован"
    echo ""
    echo "📖 Проверьте README.md для инструкций по загрузке данных"
    echo "   Обычно данные доступны через Google Drive или другой файлообменник"
else
    echo "⚠️  Не удалось клонировать репозиторий"
    echo ""
    echo "Ручная загрузка:"
    echo "1. Перейдите на: $GITHUB_REPO"
    echo "2. Проверьте README для ссылок на данные"
fi

echo ""
echo "📝 После загрузки данных выполните:"
echo "   python scripts/convert_rplan.py"

