# Датасеты для обучения моделей анализа планировок

## 🏆 Рекомендуемые датасеты

### 1. **CubiCasa5K** ⭐ (Лучший выбор)
- **Размер**: ~5,000 планировок
- **Формат**: Изображения + векторные аннотации
- **Содержит**: Стены, комнаты, двери, окна, мебель
- **Ссылка**: https://github.com/CubiCasa/CubiCasa5k
- **Лицензия**: CC BY 4.0
- **Особенности**: 
  - Высококачественные векторные аннотации
  - Разнообразие типов планировок
  - JSON-формат аннотаций

### 2. **RPLAN** 
- **Размер**: ~80,000 планировок
- **Формат**: Изображения + векторные данные
- **Ссылка**: https://github.com/art-programmer/FloorplanTransformation
- **Особенности**:
  - Очень большой датасет
  - Векторные представления стен и комнат
  - Хорошо подходит для обучения

### 3. **House-GAN++ Dataset**
- **Размер**: ~117,000 планировок
- **Ссылка**: https://github.com/lsun/HouseGAN
- **Особенности**:
  - Генерация планировок
  - Векторные представления

### 4. **FloorNet**
- **Размер**: ~1,000+ планировок
- **Ссылка**: https://github.com/art-programmer/FloorNet
- **Особенности**:
  - 3D реконструкция из 2D планов
  - Детальные аннотации

## 📥 Как скачать датасеты

### CubiCasa5K

```bash
# Создайте папку для датасета
mkdir -p data/datasets/cubicasa5k
cd data/datasets/cubicasa5k

# Скачайте датасет (требуется регистрация или доступ)
# Обычно доступен через:
# 1. GitHub releases
# 2. Google Drive
# 3. Официальный сайт проекта
```

### RPLAN

```bash
mkdir -p data/datasets/rplan
cd data/datasets/rplan

# Скачайте через GitHub или официальный репозиторий
git clone https://github.com/art-programmer/FloorplanTransformation.git
```

## 🔄 Альтернативные источники

### 1. **Kaggle**
- Поиск: "floor plan dataset"
- Ссылка: https://www.kaggle.com/datasets
- Популярные датасеты:
  - Floor Plan Dataset
  - House Layout Dataset

### 2. **Papers with Code**
- Ссылка: https://paperswithcode.com/datasets
- Поиск: "floor plan", "indoor layout"

### 3. **Roboflow Universe**
- Ссылка: https://universe.roboflow.com
- Поиск: "floor plan", "room detection"

### 4. **Создание собственного датасета**

#### Источники изображений:
- **Pinterest**: Поиск "floor plan", "apartment layout"
- **ArchDaily**: Архитектурные проекты
- **Houzz**: Планировки домов
- **Google Images**: Поиск "floor plan png", "apartment layout"

#### Инструменты для разметки:
- **LabelMe**: https://github.com/wkentaro/labelme
- **CVAT**: https://github.com/openvinotoolkit/cvat
- **Roboflow**: https://roboflow.com

## 📋 Формат данных для обучения

Для обучения моделей в этом проекте нужны:

### Структура датасета:
```
data/
├── train/
│   ├── images/
│   │   ├── plan_001.png
│   │   ├── plan_002.png
│   │   └── ...
│   └── annotations/
│       ├── plan_001.json
│       ├── plan_002.json
│       └── ...
├── val/
│   └── (аналогично train)
└── test/
    └── (аналогично train)
```

### Формат аннотации (JSON):
```json
{
  "image": "plan_001.png",
  "walls": [
    {
      "id": "wall_1",
      "from": [x1, y1],
      "to": [x2, y2],
      "thickness": 0.25,
      "role": "bearing"
    }
  ],
  "rooms": [
    {
      "id": "room_1",
      "name": "living_room",
      "polygon": [[x1, y1], [x2, y2], ...]
    }
  ],
  "openings": [
    {
      "id": "door_1",
      "type": "door",
      "wall_id": "wall_1",
      "position": 0.5,
      "width": 0.9
    }
  ],
  "objects": [
    {
      "id": "obj_1",
      "type": "sofa",
      "position": [x, y],
      "size": [w, d, h]
    }
  ]
}
```

## 🛠️ Инструменты для подготовки датасета

### 1. Конвертер из CubiCasa5K формата
Создайте скрипт для конвертации в формат проекта.

### 2. Валидатор датасета
Проверка соответствия схеме `floorplan_schema.json`.

### 3. Визуализатор
Просмотр аннотаций поверх изображений.

## 📊 Статистика датасетов

| Датасет | Размер | Формат | Качество | Сложность получения |
|---------|--------|--------|----------|---------------------|
| CubiCasa5K | 5K | Векторный | ⭐⭐⭐⭐⭐ | Средняя |
| RPLAN | 80K | Векторный | ⭐⭐⭐⭐ | Средняя |
| House-GAN++ | 117K | Векторный | ⭐⭐⭐ | Сложная |
| FloorNet | 1K+ | 3D | ⭐⭐⭐⭐ | Средняя |

## 🚀 Быстрый старт

1. **Выберите датасет** (рекомендуется CubiCasa5K)
2. **Скачайте** через официальные источники
3. **Конвертируйте** в формат проекта (если нужно)
4. **Разделите** на train/val/test (80/10/10)
5. **Начните обучение**: `python train.py --config config.yaml`

## 💡 Советы

- Начните с **CubiCasa5K** - он самый качественный и хорошо документирован
- Если нужен большой объем - используйте **RPLAN**
- Для специфических задач создайте свой датасет через разметку
- Используйте аугментацию для увеличения размера датасета

