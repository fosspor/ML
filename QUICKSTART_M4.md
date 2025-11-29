# Быстрый старт на MacBook M4

## ✅ Да, можно обучать на MacBook M4!

### Шаг 1: Установка PyTorch с поддержкой MPS

```bash
pip install torch torchvision torchaudio
```

### Шаг 2: Проверка поддержки MPS

```bash
python check_mps.py
```

Должно показать: `✓ MPS доступен: True`

### Шаг 3: Обучение

```bash
# Автоматический выбор MPS
python train.py --config config.yaml

# Или явно указать MPS
python train.py --config config.yaml --device mps
```

## Оптимальные настройки для M4

В `config.yaml` уже настроено:
- `batch_size: 4` (оптимально для M4)
- `mixed_precision: true` (ускорение)
- Автоматический выбор устройства

## Производительность

- **M4**: ~2-5 сек/итерация (batch_size=4)
- **M4 Pro/Max**: еще быстрее

## Если не хватает памяти

Уменьшите `batch_size` в `config.yaml`:
```yaml
model:
  batch_size: 2  # или даже 1
```

## Альтернатива без обучения

Если обучение не нужно, используйте LLM:
```bash
python src/inference_llm.py --image plan.png --output result.json
```

Работает мгновенно! 🚀

