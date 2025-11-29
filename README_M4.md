# Обучение на MacBook M4

## Поддержка Apple Silicon (M4/M3/M2/M1)

Проект полностью поддерживает обучение на MacBook с чипами Apple Silicon через **MPS (Metal Performance Shaders)**.

## Установка PyTorch для Apple Silicon

### Вариант 1: Официальный PyTorch (рекомендуется)

```bash
# Установка PyTorch с поддержкой MPS
pip install torch torchvision torchaudio
```

Проверьте версию PyTorch (должна быть >= 2.0.0):
```bash
python -c "import torch; print(torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

### Вариант 2: Через conda

```bash
conda install pytorch torchvision torchaudio -c pytorch
```

## Проверка поддержки MPS

```python
import torch

if torch.backends.mps.is_available():
    print("✓ MPS доступен!")
    device = torch.device("mps")
else:
    print("✗ MPS недоступен")
    device = torch.device("cpu")
```

## Обучение на M4

### Базовое использование

```bash
# Автоматический выбор устройства (MPS будет использован автоматически)
python train.py --config config.yaml

# Явное указание MPS
python train.py --config config.yaml --device mps
```

### Оптимизация для M4

В `config.yaml` уже настроены оптимальные параметры:

```yaml
model:
  batch_size: 4  # Для M4 рекомендуется 2-4 (вместо 8)
  mixed_precision: true  # Ускорение через float16
  gradient_accumulation_steps: 2  # Эмуляция большего batch size
```

### Рекомендации по batch size

- **M4 Pro/Max**: batch_size = 4-8
- **M4**: batch_size = 2-4
- **M3/M2**: batch_size = 2-4
- **M1**: batch_size = 1-2

Если получаете ошибки памяти (OOM), уменьшите `batch_size` в `config.yaml`.

## Производительность

### Ожидаемая скорость на M4

- **Обучение детектора**: ~2-5 секунд/итерация (batch_size=4)
- **Обучение сегментатора**: ~1-3 секунды/итерация (batch_size=4)
- **Инференс**: ~0.5-1 секунда на изображение

### Сравнение с другими устройствами

| Устройство | Скорость обучения | Память |
|------------|------------------|--------|
| M4 Max | ⭐⭐⭐⭐⭐ | 64-128 GB |
| M4 Pro | ⭐⭐⭐⭐ | 36-48 GB |
| M4 | ⭐⭐⭐ | 16-24 GB |
| M3 Max | ⭐⭐⭐⭐ | 48-128 GB |
| NVIDIA RTX 4090 | ⭐⭐⭐⭐⭐ | 24 GB |

**Примечание**: MPS на Apple Silicon отлично подходит для обучения, но может быть медленнее CUDA на некоторых операциях.

## Оптимизация памяти

Если не хватает памяти:

1. **Уменьшите batch_size**:
```yaml
model:
  batch_size: 2  # или даже 1
```

2. **Используйте gradient accumulation**:
```yaml
model:
  gradient_accumulation_steps: 4  # Эффективный batch = batch_size * steps
```

3. **Используйте mixed precision** (уже включено):
```yaml
model:
  mixed_precision: true
```

4. **Обучайте модели по отдельности**:
```bash
# Сначала детектор
python train.py --config config.yaml --model detector

# Потом сегментаторы
python train.py --config config.yaml --model segmenter
```

## Мониторинг использования ресурсов

```bash
# Мониторинг GPU/Neural Engine
sudo powermetrics --samplers gpu_power -i 1000

# Или через Activity Monitor
# Window > Activity Monitor > GPU History
```

## Известные ограничения MPS

1. **Некоторые операции не поддерживаются**: PyTorch автоматически переключается на CPU для неподдерживаемых операций
2. **Медленнее на некоторых операциях**: ConvTranspose2d может быть медленнее, чем на CUDA
3. **Память**: Unified Memory означает, что память разделяется между CPU и GPU

## Troubleshooting

### Ошибка: "MPS backend not available"

```bash
# Проверьте версию PyTorch
python -c "import torch; print(torch.__version__)"

# Должна быть >= 2.0.0
# Переустановите PyTorch, если версия старая
pip install --upgrade torch torchvision torchaudio
```

### Ошибка: "Out of memory"

1. Уменьшите `batch_size` в `config.yaml`
2. Увеличьте `gradient_accumulation_steps`
3. Используйте меньший размер изображения:
```yaml
data:
  image_size: [512, 512]  # вместо [1024, 1024]
```

### Медленное обучение

1. Убедитесь, что используете MPS, а не CPU:
```python
print(torch.backends.mps.is_available())  # Должно быть True
```

2. Проверьте, что модели на правильном устройстве:
```python
print(next(model.parameters()).device)  # Должно быть mps:0
```

3. Используйте mixed precision (уже включено в config)

## Пример полного цикла обучения

```bash
# 1. Подготовка данных (если есть)
# Разместите изображения в data/train/, data/val/, data/test/

# 2. Обучение
python train.py --config config.yaml --device mps

# 3. Инференс на тестовых данных
python src/inference.py \
    --image data/test/plan1.png \
    --model checkpoints/final_model.pth \
    --device mps \
    --output result.json
```

## Альтернатива: Использование без обучения

Если обучение на M4 кажется медленным, можно использовать готовые LLM:

```bash
python src/inference_llm.py --image plan.png --output result.json
```

Это работает мгновенно и не требует обучения! См. [README_LLM.md](README_LLM.md)

