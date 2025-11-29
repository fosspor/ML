# Быстрый старт: Обучение с учителем

## ✅ Что реализовано

- ✅ **Dataset класс** - загрузка изображений и аннотаций
- ✅ **Loss функции** - CombinedLoss (CE + Dice)
- ✅ **Метрики** - IoU, Pixel Accuracy, Class Accuracy
- ✅ **Цикл обучения** - с валидацией и сохранением
- ✅ **Чекпоинты** - автоматическое сохранение лучшей модели

## 🚀 Запуск

### 1. Подготовьте датасет:
```
data/
├── train/
│   ├── images/plan_001.png
│   └── annotations/plan_001.json
└── val/
    ├── images/plan_002.png
    └── annotations/plan_002.json
```

### 2. Запустите обучение:
```bash
source venv/bin/activate
python train.py --config config.yaml --device mps
```

## 📊 Что будет происходить

1. Загрузка данных из `data/train/` и `data/val/`
2. Создание масок из JSON аннотаций
3. Обучение двух моделей:
   - Сегментатор стен (3 класса)
   - Сегментатор комнат (7 классов)
4. Валидация после каждой эпохи
5. Сохранение лучшей модели

## 💾 Результаты

После обучения в `checkpoints/`:
- `best_model.pth` - лучшая модель
- `final_model.pth` - финальная модель
- `training_history.json` - метрики обучения

## 📖 Подробности

См. [TRAINING.md](TRAINING.md) для полной документации.

