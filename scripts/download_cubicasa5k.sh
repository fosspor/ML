#!/bin/bash
# Скрипт для загрузки датасета CubiCasa5K

set -e

DATASET_DIR="data/datasets/cubicasa5k"
GITHUB_REPO="https://github.com/CubiCasa/CubiCasa5k"

echo "Загрузка датасета CubiCasa5K..."
echo ""

# Создание директории
mkdir -p "$DATASET_DIR"
cd "$DATASET_DIR"

echo "📋 Информация о датасете:"
echo "   Репозиторий: $GITHUB_REPO"
echo "   Размер: ~5,000 планировок"
echo "   Лицензия: CC BY 4.0"
echo ""

echo "⚠️  ВАЖНО:"
echo "   Датасет CubiCasa5K обычно доступен через:"
echo "   1. GitHub releases (проверьте последние релизы)"
echo "   2. Google Drive (ссылка в README репозитория)"
echo "   3. Официальный сайт проекта"
echo ""

echo "📥 Попытка клонирования репозитория..."
if git clone "$GITHUB_REPO.git" . 2>/dev/null; then
    echo "✓ Репозиторий клонирован"
    echo ""
    echo "📖 Проверьте README.md для инструкций по загрузке данных"
else
    echo "⚠️  Не удалось клонировать репозиторий"
    echo ""
    echo "Ручная загрузка:"
    echo "1. Перейдите на: $GITHUB_REPO"
    echo "2. Проверьте раздел 'Releases' или 'Downloads'"
    echo "3. Скачайте архив с данными"
    echo "4. Распакуйте в: $(pwd)"
fi

echo ""
echo "📝 После загрузки данных выполните:"
echo "   python scripts/convert_cubicasa5k.py"

