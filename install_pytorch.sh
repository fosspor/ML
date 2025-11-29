#!/bin/bash
# Скрипт установки PyTorch для Apple Silicon (M4/M3/M2/M1)

echo "Установка PyTorch для Apple Silicon..."
echo ""

# Проверка Python
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python версия: $python_version"

# Установка PyTorch
echo ""
echo "Установка PyTorch, torchvision, torchaudio..."
pip3 install torch torchvision torchaudio

# Проверка установки
echo ""
echo "Проверка установки..."
python3 -c "import torch; print(f'✓ PyTorch версия: {torch.__version__}'); print(f'✓ MPS доступен: {torch.backends.mps.is_available()}')"

echo ""
echo "✓ Установка завершена!"

