#!/bin/bash
# Скрипт проверки окружения для Ubuntu

echo "=========================================="
echo "Проверка окружения для обучения (Ubuntu)"
echo "=========================================="
echo ""

# 1. Проверка Python
echo "1. Проверка Python:"
python3 --version
if [ $? -eq 0 ]; then
    echo "   ✓ Python установлен"
else
    echo "   ✗ Python не найден"
fi
echo ""

# 2. Проверка виртуального окружения
echo "2. Проверка виртуального окружения:"
if [ -d "venv" ]; then
    echo "   ✓ Виртуальное окружение найдено"
    if [ -f "venv/bin/activate" ]; then
        echo "   ✓ Файл активации найден"
    fi
else
    echo "   ⚠ Виртуальное окружение не найдено"
    echo "   Создайте: python3 -m venv venv"
fi
echo ""

# 3. Проверка NVIDIA драйверов
echo "3. Проверка NVIDIA драйверов:"
if command -v nvidia-smi &> /dev/null; then
    echo "   ✓ nvidia-smi доступен"
    echo ""
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    echo ""
else
    echo "   ✗ nvidia-smi не найден"
    echo "   Установите NVIDIA драйверы:"
    echo "   sudo apt update && sudo apt install nvidia-driver-535"
fi
echo ""

# 4. Проверка CUDA
echo "4. Проверка CUDA:"
if command -v nvcc &> /dev/null; then
    nvcc --version | grep "release"
    echo "   ✓ CUDA компилятор найден"
else
    echo "   ⚠ CUDA компилятор не найден (не критично, если PyTorch с CUDA)"
fi
echo ""

# 5. Проверка PyTorch (если venv активирован)
echo "5. Проверка PyTorch:"
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    python3 -c "import torch; print(f'   PyTorch: {torch.__version__}'); print(f'   CUDA available: {torch.cuda.is_available()}'); print(f'   CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "   ✓ PyTorch установлен"
    else
        echo "   ✗ PyTorch не установлен или ошибка импорта"
        echo "   Установите: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
    fi
else
    echo "   ⚠ Активируйте venv для проверки PyTorch"
fi
echo ""

# 6. Проверка структуры проекта
echo "6. Проверка структуры проекта:"
if [ -f "train.py" ]; then
    echo "   ✓ train.py найден"
else
    echo "   ✗ train.py не найден"
fi

if [ -f "config.yaml" ]; then
    echo "   ✓ config.yaml найден"
else
    echo "   ✗ config.yaml не найден"
fi

if [ -d "data/train" ]; then
    train_count=$(find data/train/images -type f 2>/dev/null | wc -l)
    echo "   ✓ data/train найден ($train_count изображений)"
else
    echo "   ⚠ data/train не найден"
fi

if [ -d "data/val" ]; then
    val_count=$(find data/val/images -type f 2>/dev/null | wc -l)
    echo "   ✓ data/val найден ($val_count изображений)"
else
    echo "   ⚠ data/val не найден"
fi
echo ""

# 7. Проверка скриптов
echo "7. Проверка скриптов:"
if [ -f "check_cuda.py" ]; then
    echo "   ✓ check_cuda.py найден"
else
    echo "   ⚠ check_cuda.py не найден"
fi
echo ""

# 8. Проверка памяти диска
echo "8. Проверка свободного места на диске:"
df -h . | tail -1 | awk '{print "   Свободно: " $4 " из " $2 " (" $5 " использовано)"}'
echo ""

# 9. Проверка RAM
echo "9. Проверка оперативной памяти:"
free -h | grep Mem | awk '{print "   Всего: " $2 ", Доступно: " $7}'
echo ""

echo "=========================================="
echo "Проверка завершена"
echo "=========================================="
echo ""
echo "Для запуска обучения:"
echo "  source venv/bin/activate"
echo "  python check_cuda.py"
echo "  python train.py --config config.yaml --device cuda"
echo ""

