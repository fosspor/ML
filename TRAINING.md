# Обучение с учителем (Supervised Learning)

## 📋 Обзор

Реализовано полное обучение с учителем для моделей анализа планировок:
- **Сегментация стен** (фон, перегородка, несущая стена)
- **Сегментация комнат** (6 типов комнат)

## 🏗️ Архитектура

### Модели
1. **WallSegmenter** - сегментация стен
2. **RoomSegmenter** - сегментация комнат

### Loss функции
- **CombinedLoss** = CrossEntropyLoss + DiceLoss
- Поддержка FocalLoss для дисбаланса классов

### Метрики
- **Pixel Accuracy** - точность на уровне пикселей
- **IoU (Intersection over Union)** - для каждого класса
- **Mean IoU** - средний IoU по всем классам
- **Class Accuracy** - точность для каждого класса

## 📊 Формат данных

### Структура датасета:
```
data/
├── train/
│   ├── images/
│   │   ├── plan_001.png
│   │   └── ...
│   └── annotations/
│       ├── plan_001.json
│       └── ...
└── val/
    ├── images/
    └── annotations/
```

### Формат аннотации (JSON):
```json
{
  "geometry2d": {
    "walls": [
      {
        "id": "wall_1",
        "from": [0.0, 0.0],
        "to": [1.0, 0.0],
        "thickness": 0.25,
        "role": "bearing"
      }
    ],
    "rooms": [
      {
        "id": "room_1",
        "name": "гостиная",
        "type": "living_room",
        "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
      }
    ]
  }
}
```

## 🚀 Запуск обучения

### Базовое использование:
```bash
source venv/bin/activate
python train.py --config config.yaml --device mps
```

### Параметры:
- `--config`: путь к конфигурации (по умолчанию: `config.yaml`)
- `--device`: устройство (mps/cuda/cpu, по умолчанию: автоматический выбор)

## ⚙️ Конфигурация

В `config.yaml`:

```yaml
model:
  batch_size: 4  # Для M4 рекомендуется 2-4
  learning_rate: 0.001
  num_epochs: 100
  gradient_accumulation_steps: 2  # Эмуляция большего batch size

data:
  train_dir: "data/train"
  val_dir: "data/val"
  image_size: [1024, 1024]
  normalize: true
```

## 📈 Процесс обучения

### Что происходит:
1. **Загрузка данных** - изображения и аннотации
2. **Создание масок** - автоматическая генерация масок из JSON
3. **Обучение** - forward pass, вычисление loss, backpropagation
4. **Валидация** - оценка на валидационном наборе
5. **Сохранение** - лучшая модель и чекпоинты

### Вывод метрик:
```
Epoch 1/100
----------------------------------------------------------------------
Train Epoch 1: 100%|████████| 50/50 [00:30<00:00,  1.65it/s]
Val Epoch 1: 100%|████████| 10/10 [00:05<00:00,  1.89it/s]
Стены - Train Loss: 0.5234, Val Loss: 0.4891, Val mIoU: 0.7234
Комнаты - Train Loss: 0.6123, Val Loss: 0.5678, Val mIoU: 0.6543
✓ Сохранена лучшая модель (Val mIoU: 0.6889)
```

## 💾 Сохранение моделей

### Файлы:
- `best_model.pth` - лучшая модель (по Val mIoU)
- `checkpoint_epoch_N.pth` - периодические чекпоинты (каждые 10 эпох)
- `final_model.pth` - финальная модель после обучения
- `training_history.json` - история обучения (loss, метрики)

### Структура чекпоинта:
```python
{
    'epoch': 50,
    'wall_segmenter_state_dict': {...},
    'room_segmenter_state_dict': {...},
    'wall_optimizer_state_dict': {...},
    'room_optimizer_state_dict': {...},
    'best_val_iou': 0.7234,
    'config': {...},
    'history': {...}
}
```

## 🔧 Оптимизация

### Для MacBook M4:
- `batch_size: 2-4`
- `gradient_accumulation_steps: 2-4`
- Используйте MPS: `--device mps`

### Для больших датасетов:
- Увеличьте `batch_size` (если позволяет память)
- Используйте `mixed_precision: true` в config
- Уменьшите `image_size` для экономии памяти

## 📊 Мониторинг

### Метрики в реальном времени:
- Loss (train/val)
- Mean IoU (train/val)
- Pixel Accuracy
- Class-wise IoU

### История обучения:
После обучения проверьте `checkpoints/training_history.json`:
```json
{
  "train": {
    "loss": [0.5234, 0.4567, ...],
    "mean_iou": [0.6234, 0.7123, ...]
  },
  "val": {
    "loss": [0.4891, 0.4234, ...],
    "mean_iou": [0.6889, 0.7456, ...]
  }
}
```

## 🐛 Troubleshooting

### Ошибка: "Директория с данными не найдена"
**Решение**: Создайте структуру датасета или используйте LLM-подход:
```bash
python src/inference_llm.py --image plan.png
```

### Ошибка: "Out of memory"
**Решение**: 
- Уменьшите `batch_size` в config.yaml
- Увеличьте `gradient_accumulation_steps`
- Уменьшите `image_size`

### Медленное обучение
**Решение**:
- Убедитесь, что используется MPS: `--device mps`
- Проверьте `python check_mps.py`
- Уменьшите `image_size`

## 📚 Дополнительно

- **Loss функции**: `src/training/losses.py`
- **Метрики**: `src/training/metrics.py`
- **Dataset**: `src/data/floorplan_dataset.py`
- **Модели**: `src/models/floorplan_detector.py`

