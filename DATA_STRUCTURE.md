# Структура данных для обучения

## 📁 Куда закидывать планировки

### Структура папок:

```
data/
├── train/
│   ├── images/          ← СЮДА закидывайте PNG/JPEG для обучения
│   │   ├── plan_001.png
│   │   ├── plan_002.jpg
│   │   ├── plan_003.jpeg
│   │   └── ...
│   └── annotations/     ← СЮДА закидывайте JSON аннотации
│       ├── plan_001.json
│       ├── plan_002.json
│       ├── plan_003.json
│       └── ...
│
├── val/                  ← Для валидации (10-20% данных)
│   ├── images/
│   │   ├── plan_101.png
│   │   └── ...
│   └── annotations/
│       ├── plan_101.json
│       └── ...
│
└── test/                 ← Для тестирования (опционально)
    ├── images/
    └── annotations/
```

## 🚀 Быстрая подготовка

### ⚠️ ВАЖНО: НЕ кидайте одни и те же фотки в train и val!

Данные должны быть **РАЗНЫЕ** в train и val!

### Вариант 1: Автоматическое разделение (РЕКОМЕНДУЕТСЯ)

```bash
# 1. Закиньте ВСЕ ваши PNG/JPEG в одну папку (например, my_floorplans/)
# 2. Запустите скрипт - он сам разделит на train/val/test
python scripts/split_dataset.py --source my_floorplans/
```

Скрипт автоматически:
- ✅ Разделит файлы (80% train, 15% val, 5% test)
- ✅ Гарантирует, что файлы в train и val РАЗНЫЕ
- ✅ Скопирует в правильные папки

### Вариант 2: Вручную (если нужно)

```bash
# Создайте папки
mkdir -p data/{train,val,test}/{images,annotations}

# Вручную разделите файлы:
# - 80% в data/train/images/
# - 15-20% в data/val/images/  (ДРУГИЕ файлы!)
# - 5-10% в data/test/images/   (тоже ДРУГИЕ!)
```

## 📝 Важно!

1. **Имена файлов должны совпадать**:
   - `plan_001.png` → `plan_001.json`
   - `plan_002.jpg` → `plan_002.json`

2. **Формат аннотаций** (JSON):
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
           "type": "living_room",
           "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
         }
       ]
     }
   }
   ```

3. **Разделение данных**:
   - **train**: 80% - для обучения
   - **val**: 10-20% - для валидации
   - **test**: 10% - для финального тестирования (опционально)

## 🔧 Создание структуры

Выполните:
```bash
mkdir -p data/train/images data/train/annotations
mkdir -p data/val/images data/val/annotations
mkdir -p data/test/images data/test/annotations
```

Или используйте скрипт:
```bash
bash scripts/create_data_structure.sh
```

