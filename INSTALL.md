# Инструкция по установке

## Для MacBook M4/M3/M2/M1 (Apple Silicon)

### Шаг 1: Установите основные зависимости

```bash
pip install -r requirements.txt
```

**Примечание**: PyTorch НЕ установится через requirements.txt (это нормально).

### Шаг 2: Установите PyTorch отдельно

PyTorch для Apple Silicon нужно устанавливать отдельной командой:

```bash
pip install torch torchvision torchaudio
```

Или используйте скрипт:

```bash
./install_pytorch.sh
```

### Шаг 3: Проверьте установку

```bash
python check_mps.py
```

Должно показать: `✓ MPS доступен: True`

## Для других систем (Linux/Windows с CUDA)

### Установка PyTorch с CUDA

```bash
# Для CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Для CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Устранение проблем

### Ошибка: Python 3.15 слишком новый

**Проблема**: Python 3.15 еще не поддерживается многими пакетами (PyO3, pydantic-core и др.)

**Решение 1 (рекомендуется)**: Используйте Python 3.12 или 3.13:
```bash
# Установка Python 3.12 через Homebrew
brew install python@3.12

# Использование Python 3.12
python3.12 -m pip install -r requirements-minimal.txt
```

**Решение 2**: Установите системные зависимости через Homebrew:
```bash
./install_macos.sh
```

**Решение 3**: Используйте предкомпилированные wheels:
```bash
pip install --only-binary=:all: pillow shapely opencv-python
```

### Ошибка: "Failed to build scipy" или "Failed to build scikit-learn"

**Проблема**: Компиляция scipy/scikit-learn на macOS может вызывать проблемы.

**Решение 1**: Используйте минимальные зависимости (без scikit-learn):
```bash
pip install -r requirements-minimal.txt
```

**Решение 2**: Установите scipy/scikit-learn через conda (если установлен):
```bash
conda install scipy scikit-learn scikit-image
```

**Решение 3**: Установите предкомпилированные wheels:
```bash
pip install --only-binary=all scipy scikit-learn scikit-image
```

**Решение 4**: Установите через Homebrew (для macOS):
```bash
brew install openblas
export OPENBLAS=$(brew --prefix openblas)
pip install scipy scikit-learn scikit-image
```

**Примечание**: scikit-learn и scikit-image **не обязательны** для базовой работы проекта.

### Ошибка: "jpeg library not found" (Pillow)

**Решение**: Установите через Homebrew:
```bash
brew install jpeg libpng
pip install pillow
```

### Ошибка: "geos-config not found" (Shapely)

**Решение**: Установите через Homebrew:
```bash
brew install geos
pip install shapely
```

### Ошибка: "Could not find a version that satisfies the requirement torch>=2.0.0"

**Решение**: Установите PyTorch отдельно (не через requirements.txt):

```bash
pip install torch torchvision torchaudio
```

### Ошибка: "MPS backend not available"

**Проверьте**:
1. Версия PyTorch >= 2.0.0: `python -c "import torch; print(torch.__version__)"`
2. macOS версия >= 12.3
3. MacBook с Apple Silicon (M1/M2/M3/M4)

**Решение**: Переустановите PyTorch:
```bash
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

### Ошибка: "No module named 'torch'"

**Решение**: Убедитесь, что используете правильный Python:
```bash
python3 -m pip install torch torchvision torchaudio
```

## Проверка установки

После установки выполните:

```bash
python check_mps.py
```

Ожидаемый вывод для MacBook M4:
```
✓ PyTorch версия: 2.x.x
✓ MPS встроен: True
✓ MPS доступен: True
🎉 MPS доступен! Можно использовать GPU на Apple Silicon
```

