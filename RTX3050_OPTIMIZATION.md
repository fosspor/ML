# Оптимизация для RTX 3050 Laptop (4GB VRAM)

## 🎯 Специальные настройки для RTX 3050 Laptop

Проект автоматически определяет RTX 3050 Laptop и применяет специальные оптимизации для работы с ограниченной памятью (4GB VRAM).

## ⚙️ Автоматические оптимизации

При обнаружении RTX 3050 Laptop автоматически применяются:

1. **Batch size**: 2 (вместо 16)
2. **Gradient accumulation**: 4 шага (эффективный batch = 2 × 4 = 8)
3. **Image size**: 512×512 (вместо 1024×1024)
4. **torch.compile**: отключен (экономия памяти)
5. **Mixed precision**: включен (ОБЯЗАТЕЛЬНО, экономит ~50% памяти)
6. **DataLoader workers**: 2 (вместо 8)
7. **Prefetch factor**: 1 (вместо 2)

## 📊 Использование памяти

### Оптимальные настройки:
- **Batch size**: 2
- **Image size**: 512×512
- **Mixed precision**: ✅ Включен
- **Gradient accumulation**: 4

### Если все еще не хватает памяти:

1. **Уменьшите batch size до 1**:
```yaml
model:
  batch_size: 1
  gradient_accumulation_steps: 8  # Эффективный batch = 8
```

2. **Уменьшите размер изображений**:
```yaml
data:
  image_size: [384, 384]  # или даже [256, 256]
```

3. **Отключите кэширование масок** (медленнее, но экономит память):
```yaml
data:
  cache_masks: false
```

4. **Используйте более легкий backbone**:
```yaml
model:
  backbone: "mobilenet-v3"  # вместо resnet50
```

## 🚀 Запуск обучения

```bash
# Проверка CUDA
python check_cuda.py

# Запуск обучения (автоматически определит RTX 3050)
python train.py --config config.yaml --device cuda
```

## 📈 Ожидаемая производительность

На RTX 3050 Laptop с оптимизированными настройками:

- **Скорость обучения**: ~3-8 секунд/итерация
- **Использование памяти**: ~3.5-3.8 GB / 4 GB
- **Эффективный batch size**: 8 (через gradient accumulation)

## ⚠️ Важные замечания

1. **Mixed precision ОБЯЗАТЕЛЕН** - без него обучение не поместится в 4GB
2. **Не увеличивайте batch_size** выше 2 без проверки памяти
3. **Мониторьте память** во время обучения: `nvidia-smi -l 1`
4. **Закройте другие приложения**, использующие GPU

## 🔧 Мониторинг памяти

Во время обучения в отдельном терминале:

```bash
# Обновление каждую секунду
watch -n 1 nvidia-smi

# Или
nvidia-smi -l 1
```

## 🐛 Решение проблем

### Ошибка: "Out of memory"

1. Уменьшите batch_size до 1
2. Уменьшите image_size до [384, 384]
3. Увеличьте gradient_accumulation_steps до 8
4. Закройте другие программы, использующие GPU

### Медленное обучение

1. Убедитесь, что mixed_precision включен
2. Проверьте, что используется CUDA, а не CPU
3. Увеличьте num_workers до 4 (если хватает системной памяти)

## 📝 Текущие настройки в config.yaml

```yaml
model:
  batch_size: 2  # Для RTX 3050 Laptop
  gradient_accumulation_steps: 4  # Эффективный batch = 8
  mixed_precision: true  # ОБЯЗАТЕЛЬНО
  use_torch_compile: false  # Отключено для экономии памяти

data:
  image_size: [512, 512]  # Оптимально для 4GB
```

## ✅ Проверка оптимизаций

После запуска обучения вы должны увидеть:

```
✓ Обнаружен GPU: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB)
✓ Обнаружен RTX 3050 Laptop - применяются специальные оптимизации
  • Batch size: 2
  • Gradient accumulation: 4 (эффективный batch = 8)
  • Image size: 512x512
  • torch.compile: отключен
✓ Mixed precision: включен (ОБЯЗАТЕЛЬНО для экономии памяти)
```

