#!/bin/bash
# Скрипт установки зависимостей для macOS (Apple Silicon)

echo "Установка зависимостей для macOS..."
echo ""

# Проверка Homebrew
if ! command -v brew &> /dev/null; then
    echo "⚠️  Homebrew не установлен. Установите его:"
    echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
    exit 1
fi

echo "✓ Homebrew найден"

# Установка системных зависимостей
echo ""
echo "Установка системных библиотек через Homebrew..."
brew install jpeg libpng geos

# Установка Python пакетов с предкомпилированными wheels
echo ""
echo "Установка Python пакетов..."

# Базовые пакеты (должны работать)
pip3 install --upgrade pip setuptools wheel

# Установка с предкомпилированными wheels (если доступны)
pip3 install numpy jsonschema pyyaml tqdm

# Попытка установить остальные с предкомпилированными wheels
pip3 install --only-binary=:all: opencv-python pillow shapely || {
    echo "⚠️  Некоторые пакеты требуют компиляции. Установка с системными библиотеками..."
    export PKG_CONFIG_PATH="/opt/homebrew/lib/pkgconfig:$PKG_CONFIG_PATH"
    pip3 install opencv-python pillow shapely
}

# LLM пакеты (должны работать)
pip3 install openai anthropic

echo ""
echo "✓ Установка завершена!"
echo ""
echo "Теперь установите PyTorch отдельно:"
echo "  pip3 install torch torchvision torchaudio"

