# Команды для проверки и запуска на Ubuntu

## 🔍 Быстрая проверка всего окружения

```bash
# Сделать скрипт исполняемым и запустить
chmod +x check_ubuntu.sh
./check_ubuntu.sh
```

---

## 📋 Пошаговая проверка вручную

### 1. Проверка системы и Python

```bash
# Версия Ubuntu
lsb_release -a

# Версия Python
python3 --version

# Путь к Python
which python3
```

### 2. Проверка NVIDIA GPU и драйверов

```bash
# Информация о GPU
nvidia-smi

# Детальная информация
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,temperature.gpu --format=csv

# Мониторинг в реальном времени
watch -n 1 nvidia-smi
```

### 3. Проверка CUDA

```bash
# Версия CUDA компилятора (если установлен)
nvcc --version

# Версия CUDA runtime (через nvidia-smi)
nvidia-smi | grep "CUDA Version"
```

### 4. Проверка виртуального окружения

```bash
# Переход в проект
cd /path/to/sterttttt

# Проверка наличия venv
ls -la venv/

# Активация
source venv/bin/activate

# Проверка, что активировано (должно показать venv в начале)
which python
```

### 5. Проверка PyTorch и CUDA

```bash
# Активируйте venv сначала
source venv/bin/activate

# Проверка PyTorch
python3 -c "import torch; print('PyTorch:', torch.__version__)"

# Проверка CUDA в PyTorch
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"

# Детальная проверка GPU
python3 -c "import torch; print('GPU count:', torch.cuda.device_count()); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}, Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB') for i in range(torch.cuda.device_count())]"
```

### 6. Запуск скрипта проверки CUDA

```bash
source venv/bin/activate
python check_cuda.py
```

### 7. Проверка структуры данных

```bash
# Проверка структуры директорий
tree -L 3 data/ 2>/dev/null || find data/ -type d -maxdepth 2

# Количество изображений для обучения
find data/train/images -type f | wc -l

# Количество аннотаций для обучения
find data/train/annotations -type f | wc -l

# Количество изображений для валидации
find data/val/images -type f | wc -l

# Количество аннотаций для валидации
find data/val/annotations -type f | wc -l
```

### 8. Проверка конфигурации

```bash
# Просмотр config.yaml
cat config.yaml

# Проверка синтаксиса YAML
python3 -c "import yaml; yaml.safe_load(open('config.yaml'))" && echo "✓ YAML валиден"
```

### 9. Проверка зависимостей

```bash
source venv/bin/activate

# Список установленных пакетов
pip list | grep -E "torch|numpy|pillow|opencv"

# Проверка конкретных пакетов
pip show torch torchvision torchaudio
```

### 10. Проверка ресурсов системы

```bash
# Свободное место на диске
df -h .

# Оперативная память
free -h

# Использование CPU
top -bn1 | head -20
```

---

## 🚀 Команды для запуска обучения

### Полная проверка перед обучением

```bash
# 1. Переход в проект
cd /path/to/sterttttt

# 2. Активация окружения
source venv/bin/activate

# 3. Проверка CUDA
python check_cuda.py

# 4. Проверка данных
ls -lh data/train/images/ | head -5
ls -lh data/val/images/ | head -5

# 5. Запуск обучения
python train.py --config config.yaml --device cuda
```

### Мониторинг во время обучения

```bash
# В отдельном терминале - мониторинг GPU
watch -n 1 nvidia-smi

# Или с обновлением каждую секунду
nvidia-smi -l 1

# Мониторинг процессов Python
watch -n 1 "ps aux | grep python"
```

---

## 🔧 Установка зависимостей (если нужно)

### Установка NVIDIA драйверов

```bash
# Обновление системы
sudo apt update

# Установка драйверов (версия зависит от вашей карты)
sudo apt install nvidia-driver-535

# Перезагрузка после установки
sudo reboot
```

### Установка CUDA Toolkit (опционально)

```bash
# Если нужен CUDA toolkit для разработки
# Скачайте с https://developer.nvidia.com/cuda-downloads
# Или через apt (версия зависит от Ubuntu)
sudo apt install nvidia-cuda-toolkit
```

### Установка PyTorch с CUDA

```bash
# Активируйте venv
source venv/bin/activate

# Для CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Для CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Проверка установки
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### Установка остальных зависимостей

```bash
source venv/bin/activate
pip install -r requirements.txt
```

---

## 🐛 Решение проблем

### Проблема: nvidia-smi не найден

```bash
# Проверка наличия NVIDIA карты
lspci | grep -i nvidia

# Установка драйверов
sudo ubuntu-drivers devices
sudo ubuntu-drivers autoinstall
sudo reboot
```

### Проблема: CUDA недоступен в PyTorch

```bash
# Проверка версии CUDA в системе
nvidia-smi | grep "CUDA Version"

# Переустановка PyTorch с правильной версией CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Проблема: Out of memory

```bash
# Проверка использования памяти GPU
nvidia-smi

# Очистка памяти (если есть зависшие процессы)
sudo fuser -v /dev/nvidia*
# Убейте процессы, использующие GPU
```

### Проблема: Нет данных

```bash
# Проверка структуры
ls -la data/train/
ls -la data/val/

# Если нет данных, создайте структуру
mkdir -p data/train/images data/train/annotations
mkdir -p data/val/images data/val/annotations
mkdir -p data/test/images data/test/annotations
```

---

## 📊 Полезные команды для мониторинга

### Мониторинг GPU в реальном времени

```bash
# Простой мониторинг
watch -n 1 nvidia-smi

# С сохранением в файл
nvidia-smi -l 1 > gpu_monitor.log

# Только использование памяти
watch -n 1 "nvidia-smi --query-gpu=memory.used,memory.total --format=csv"
```

### Мониторинг процессов

```bash
# Процессы Python
ps aux | grep python

# Использование памяти процессами
ps aux --sort=-%mem | head -10

# Использование CPU
htop
```

### Мониторинг диска

```bash
# Использование диска по директориям
du -sh * | sort -h

# Размер чекпоинтов
du -sh checkpoints/
```

---

## ✅ Чеклист перед обучением

```bash
# Выполните все команды для проверки:

# 1. GPU доступен
nvidia-smi

# 2. PyTorch с CUDA
source venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(), 'CUDA недоступен!'"

# 3. Данные на месте
[ -d "data/train" ] && [ -d "data/val" ] && echo "✓ Данные найдены"

# 4. Конфигурация валидна
python -c "import yaml; yaml.safe_load(open('config.yaml'))" && echo "✓ Config валиден"

# 5. Скрипты на месте
[ -f "train.py" ] && [ -f "check_cuda.py" ] && echo "✓ Скрипты найдены"

echo "Готово к обучению!"
```

---

## 🎯 Быстрый старт (одна команда)

```bash
cd /path/to/sterttttt && source venv/bin/activate && python check_cuda.py && python train.py --config config.yaml --device cuda
```

