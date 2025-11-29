# Как подготовить данные для обучения

## 🎯 Главное правило

**НЕ кидайте одни и те же фотки в train и val!**

Данные должны быть **РАЗНЫЕ**:
- ✅ **Train**: 80% ваших изображений
- ✅ **Val**: 15-20% ваших изображений (ДРУГИЕ файлы!)
- ✅ **Test**: 5-10% ваших изображений (тоже ДРУГИЕ!)

## 🚀 Простой способ (рекомендуется)

### Шаг 1: Закиньте ВСЕ фотки в одну папку

Создайте папку, например `my_floorplans/`, и закиньте туда:
- Все ваши PNG/JPEG файлы
- Все JSON аннотации (если есть)

```
my_floorplans/
├── plan_001.png
├── plan_001.json
├── plan_002.jpg
├── plan_002.json
├── plan_003.png
└── ...
```

### Шаг 2: Запустите скрипт разделения

```bash
python scripts/split_dataset.py --source my_floorplans/
```

Скрипт автоматически:
- ✅ Разделит файлы на train/val/test (80/15/5)
- ✅ Скопирует изображения в правильные папки
- ✅ Скопирует JSON аннотации (если есть)
- ✅ **Гарантирует, что файлы в train и val РАЗНЫЕ**

### Шаг 3: Готово!

После этого структура будет:
```
data/
├── train/images/     ← 80% ваших файлов (РАЗНЫЕ)
├── train/annotations/
├── val/images/       ← 15% ваших файлов (ДРУГИЕ!)
├── val/annotations/
├── test/images/      ← 5% ваших файлов (тоже ДРУГИЕ!)
└── test/annotations/
```

## 📝 Примеры использования

### Вариант 1: Все в одной папке
```bash
# Закиньте все файлы в my_floorplans/
python scripts/split_dataset.py --source my_floorplans/
```

### Вариант 2: Изображения и аннотации отдельно
```bash
python scripts/split_dataset.py \
  --source /path/to/images \
  --annotations /path/to/annotations
```

### Вариант 3: Кастомное разделение
```bash
python scripts/split_dataset.py \
  --source my_floorplans/ \
  --train-ratio 0.8 \
  --val-ratio 0.2 \
  --test-ratio 0.0  # Без тестового набора
```

## ⚠️ Что НЕ делать

### ❌ НЕПРАВИЛЬНО:
```
data/train/images/plan_001.png
data/val/images/plan_001.png   ← ТА ЖЕ САМАЯ фотка!
```
Это вызовет **data leakage** - модель "запомнит" данные из train и покажет завышенные метрики на val.

### ✅ ПРАВИЛЬНО:
```
data/train/images/plan_001.png
data/train/images/plan_002.png
data/train/images/plan_003.png
...

data/val/images/plan_050.png   ← ДРУГАЯ фотка!
data/val/images/plan_051.png   ← ДРУГАЯ фотка!
...
```

## 🔍 Проверка

После разделения проверьте:
```bash
# Посмотрите, что файлы разные
ls data/train/images/ | head -5
ls data/val/images/ | head -5

# Должны быть РАЗНЫЕ имена файлов!
```

## 💡 Советы

1. **Минимум данных**: 
   - Train: хотя бы 50-100 изображений
   - Val: хотя бы 10-20 изображений

2. **Если данных мало**:
   - Используйте только train/val (без test)
   - Установите `--test-ratio 0.0`

3. **Воспроизводимость**:
   - Скрипт использует seed=42 по умолчанию
   - Разделение будет одинаковым при каждом запуске

4. **Если нет JSON аннотаций**:
   - Скрипт все равно разделит изображения
   - Но для обучения нужны будут аннотации
   - Можно использовать LLM-подход: `python src/inference_llm.py`

## 🚀 После подготовки

Когда данные готовы:
```bash
python train.py --config config.yaml --device mps
```

