# Все команды для запуска обучения (CUDA)
## 🎯 Оптимизировано для RTX 3050 Laptop (4GB VRAM)

## 🚀 Быстрый запуск (все в одной строке)

```bash
cd /Users/fosspor/Downloads/sterttttt && source venv/bin/activate && python train.py --config config.yaml --device cuda
```

---

## 📋 Пошаговые команды

### 1. Переход в директорию проекта
```bash
cd /Users/fosspor/Downloads/sterttttt
```

### 2. Активация виртуального окружения
```bash
source venv/bin/activate
```

### 3. Проверка поддержки CUDA (рекомендуется)
```bash
python check_cuda.py
```

### 4. Запуск обучения

#### Вариант A: Автоматический выбор устройства (рекомендуется)
```bash
python train.py --config config.yaml
```
*CUDA будет выбран автоматически, если доступен*

#### Вариант B: Явное указание CUDA
```bash
python train.py --config config.yaml --device cuda
```

#### Вариант C: Обучение на CPU (если CUDA недоступен)
```bash
python train.py --config config.yaml --device cpu
```

---

## 🔧 Дополнительные команды

### Проверка версии PyTorch и CUDA
```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
```

### Проверка информации о GPU
```bash
nvidia-smi
```

### Проверка структуры данных
```bash
ls -la data/train/images/ | head -5
ls -la data/train/annotations/ | head -5
ls -la data/val/images/ | head -5
```

### Запуск инференса (после обучения)
```bash
python src/inference.py \
    --image data/test/plan1.png \
    --model checkpoints/best_model.pth \
    --device cuda \
    --output result.json
```

### Альтернатива: LLM-инференс (без обучения)
```bash
python src/inference_llm.py --image plan.png --output result.json
```

---

## 📊 Мониторинг обучения

### Просмотр логов в реальном времени
```bash
python train.py --config config.yaml --device cuda 2>&1 | tee training.log
```

### Проверка сохраненных чекпоинтов
```bash
ls -lh checkpoints/
```

### Просмотр истории обучения
```bash
cat checkpoints/training_history.json
```

---

## 🛠️ Устранение проблем

### Если не хватает памяти - уменьшить batch_size
```bash
# Отредактируйте config.yaml:
# model:
#   batch_size: 2  # вместо 4
```

### Переустановка PyTorch с поддержкой CUDA
```bash
# Для CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Для CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Проверка версии CUDA в системе
nvidia-smi
```

### Мониторинг использования GPU
```bash
# В другом терминале во время обучения:
watch -n 1 nvidia-smi

# Или с обновлением каждую секунду:
nvidia-smi -l 1
```

---

## 📝 Полный пример запуска

```bash
# 1. Переход в проект
cd /Users/fosspor/Downloads/sterttttt

# 2. Активация окружения
source venv/bin/activate

# 3. Проверка CUDA (рекомендуется)
python check_cuda.py

# 4. Запуск обучения
python train.py --config config.yaml --device cuda
```

# Обучение будет продолжаться до завершения всех эпох (100 по умолчанию)
# Лучшая модель сохранится в checkpoints/best_model.pth
```

---

## ⚡ Однострочные команды для копирования

```bash
# Полный запуск с проверкой
cd /Users/fosspor/Downloads/sterttttt && source venv/bin/activate && python check_cuda.py && python train.py --config config.yaml --device cuda

# Только обучение
cd /Users/fosspor/Downloads/sterttttt && source venv/bin/activate && python train.py --config config.yaml --device cuda

# Обучение с логированием
cd /Users/fosspor/Downloads/sterttttt && source venv/bin/activate && python train.py --config config.yaml --device cuda 2>&1 | tee training_$(date +%Y%m%d_%H%M%S).log
```
```

---

## 📌 Важные заметки (RTX 3050 Laptop)

- **Batch size**: Автоматически оптимизируется до 2 для RTX 3050 Laptop (4GB)
- **Gradient accumulation**: 4 шага (эффективный batch = 8)
- **Image size**: 512×512 (оптимально для 4GB VRAM)
- **Mixed precision**: Включен ОБЯЗАТЕЛЬНО (экономит ~50% памяти)
- **torch.compile**: Отключен для экономии памяти на RTX 3050
- **Эпохи**: 100 по умолчанию (можно изменить в config.yaml)
- **Чекпоинты**: Сохраняются каждые 10 эпох + лучшая модель
- **cuDNN**: Автоматически включен benchmark для ускорения
- **См. подробности**: [RTX3050_OPTIMIZATION.md](RTX3050_OPTIMIZATION.md)

---

## 🎯 Результаты обучения

После завершения обучения:
- `checkpoints/best_model.pth` - лучшая модель по валидации
- `checkpoints/final_model.pth` - финальная модель
- `checkpoints/training_history.json` - история метрик
- `checkpoints/checkpoint_epoch_*.pth` - периодические чекпоинты

