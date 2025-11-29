"""
Скрипт для обучения моделей анализа планировок (обучение с учителем).
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
from tqdm import tqdm
import json
from datetime import datetime
from typing import Dict
import os

# Оптимизации для CUDA
if torch.cuda.is_available():
    # Оптимизации для CUDA
    torch.backends.cudnn.benchmark = True  # Ускорение для фиксированных размеров
    torch.backends.cudnn.deterministic = False  # Для производительности

from src.models.floorplan_detector import FloorPlanDetector, WallSegmenter, RoomSegmenter
from src.models.wall_classifier import WallClassifier
from src.data.floorplan_dataset import FloorPlanDataset, collate_fn
from src.data.transforms import get_train_transforms, get_val_transforms
from src.training.losses import CombinedLoss
from src.training.metrics import calculate_metrics


def train_segmenter(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    gradient_accumulation_steps: int = 1,
    use_mixed_precision: bool = True
) -> Dict[str, float]:
    """
    Обучение сегментатора (стены или комнаты) с оптимизацией для CUDA.
    
    Returns:
        Словарь с метриками обучения
    """
    model.train()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    # Mixed precision для CUDA (ускоряет обучение в 2-3 раза)
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    use_amp = use_mixed_precision and device.type == 'cuda'
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Train Epoch {epoch}")):
        # Перенос данных на устройство (оптимизировано для CUDA)
        images = batch['images'].to(device, non_blocking=True)  # non_blocking=True для CUDA
        masks = batch['wall_masks'].to(device, non_blocking=True)
        
        # Forward pass с mixed precision для CUDA
        if use_amp and device.type == 'cuda':
            with torch.cuda.amp.autocast():
                outputs = model(images)
                if isinstance(criterion, CombinedLoss):
                    loss_dict = criterion(outputs, masks)
                    loss = loss_dict['total']
                else:
                    loss = criterion(outputs, masks)
                loss = loss / gradient_accumulation_steps
        else:
            outputs = model(images)
            if isinstance(criterion, CombinedLoss):
                loss_dict = criterion(outputs, masks)
                loss = loss_dict['total']
            else:
                loss = criterion(outputs, masks)
            loss = loss / gradient_accumulation_steps
        
        # Backward pass
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            if use_amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            
            # Агрессивная очистка кэша CUDA для малых GPU (RTX 3050 и т.д.)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                # Дополнительная очистка каждые 10 батчей для экономии памяти
                if (batch_idx + 1) % 10 == 0:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        
        total_loss += loss.item() * gradient_accumulation_steps
        
        # Сохранение предсказаний для метрик (на последнем батче)
        if batch_idx == len(dataloader) - 1:
            all_predictions.append(outputs.detach().cpu())
            all_targets.append(masks.detach().cpu())
    
    # Вычисление метрик
    if all_predictions:
        predictions = torch.cat(all_predictions, dim=0)
        targets = torch.cat(all_targets, dim=0)
        metrics = calculate_metrics(predictions, targets, num_classes=outputs.shape[1])
    else:
        metrics = {}
    
    avg_loss = total_loss / len(dataloader)
    metrics['loss'] = avg_loss
    
    return metrics


def validate_segmenter(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    use_mixed_precision: bool = True
) -> Dict[str, float]:
    """
    Валидация сегментатора.
    
    Returns:
        Словарь с метриками валидации
    """
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    use_amp = use_mixed_precision and device.type == 'cuda'
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Val Epoch {epoch}"):
            images = batch['images'].to(device, non_blocking=True)
            masks = batch['wall_masks'].to(device, non_blocking=True)
            
            # Forward pass
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                outputs_cpu = outputs
                masks_cpu = masks
            else:
                outputs = model(images)
                outputs_cpu = outputs
                masks_cpu = masks
            
            # Loss
            if isinstance(criterion, CombinedLoss):
                loss_dict = criterion(outputs_cpu, masks_cpu)
                loss = loss_dict['total']
            else:
                loss = criterion(outputs_cpu, masks_cpu)
            
            total_loss += loss.item()
            
            # Сохранение для метрик
            all_predictions.append(outputs_cpu)
            all_targets.append(masks_cpu)
    
    # Вычисление метрик
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    metrics = calculate_metrics(predictions, targets, num_classes=outputs.shape[1])
    
    avg_loss = total_loss / len(dataloader)
    metrics['loss'] = avg_loss
    
    return metrics


def get_device(device_arg: str = None):
    """
    Автоматическое определение лучшего доступного устройства.
    Приоритет: CUDA > CPU
    """
    if device_arg:
        if device_arg == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        elif device_arg == "cuda" and not torch.cuda.is_available():
            print("⚠ CUDA запрошен, но недоступен. Используется CPU.")
            return torch.device("cpu")
        else:
            return torch.device(device_arg)
    
    # Автоматический выбор
    if torch.cuda.is_available():
        print(f"✓ Используется CUDA GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA версия: {torch.version.cuda}")
        print(f"  Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        return torch.device("cuda")
    else:
        print("⚠ Используется CPU (CUDA GPU не обнаружен)")
        return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description='Обучение моделей анализа планировок')
    parser.add_argument('--config', type=str, default='config.yaml', help='Путь к конфигурации')
    parser.add_argument('--device', type=str, default=None, 
                       help='Устройство (cpu/cuda). По умолчанию: автоматический выбор (CUDA приоритет)')
    
    args = parser.parse_args()
    
    # Загрузка конфигурации
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Определение устройства
    device = get_device(args.device)
    print(f"Устройство: {device}")
    
    # Оптимизация для CUDA
    use_mixed_precision = config['model'].get('mixed_precision', True)
    use_torch_compile = config['model'].get('use_torch_compile', False)
    
    if device.type == "cuda":
        # Проверка доступной памяти GPU
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        gpu_name = torch.cuda.get_device_name(0)
        original_batch_size = config['model'].get('batch_size', 16)
        
        print(f"✓ Обнаружен GPU: {gpu_name} ({gpu_memory_gb:.1f} GB)")
        
        # Специальная оптимизация для RTX 3050 Laptop (4GB)
        is_rtx_3050_laptop = "3050" in gpu_name and gpu_memory_gb <= 4.5
        
        if is_rtx_3050_laptop:
            print("✓ Обнаружен RTX 3050 Laptop - применяются специальные оптимизации")
            # Принудительная оптимизация для 4GB
            optimal_batch_size = 2
            config['model']['batch_size'] = optimal_batch_size
            config['model']['gradient_accumulation_steps'] = 4  # Эффективный batch = 8
            config['model']['use_torch_compile'] = False  # Отключаем для экономии памяти
            config['data']['image_size'] = [512, 512]  # Уменьшаем размер изображений
            use_torch_compile = False  # Обновляем локальную переменную
            print(f"  • Batch size: {optimal_batch_size}")
            print(f"  • Gradient accumulation: 4 (эффективный batch = 8)")
            print(f"  • Image size: 512x512")
            print(f"  • torch.compile: отключен")
        else:
            # Автоматическая оптимизация batch size в зависимости от памяти GPU
            if gpu_memory_gb >= 24:  # RTX 4090, A100 и т.д.
                optimal_batch_size = min(32, original_batch_size)
            elif gpu_memory_gb >= 16:  # RTX 4080, RTX 3080 Ti и т.д.
                optimal_batch_size = min(16, original_batch_size)
            elif gpu_memory_gb >= 12:  # RTX 4070, RTX 3080 и т.д.
                optimal_batch_size = min(12, original_batch_size)
            elif gpu_memory_gb >= 8:  # RTX 4060, RTX 3070 и т.д.
                optimal_batch_size = min(8, original_batch_size)
            elif gpu_memory_gb >= 6:  # RTX 3060, RTX 2060 и т.д.
                optimal_batch_size = min(4, original_batch_size)
            else:  # Меньше 6GB (RTX 3050 и т.д.)
                optimal_batch_size = min(2, original_batch_size)
            
            if original_batch_size > optimal_batch_size:
                config['model']['batch_size'] = optimal_batch_size
                print(f"✓ Batch size оптимизирован до {optimal_batch_size} для GPU ({gpu_memory_gb:.1f} GB)")
        
        # Дополнительные оптимизации памяти для малых GPU
        if gpu_memory_gb < 8:
            # Очистка кэша перед обучением
            torch.cuda.empty_cache()
            print("✓ Кэш CUDA очищен для экономии памяти")
        
        print(f"✓ Mixed precision: {'включен (ОБЯЗАТЕЛЬНО для экономии памяти)' if use_mixed_precision else 'выключен'}")
        print(f"✓ Torch.compile: {'включен' if use_torch_compile else 'выключен (экономия памяти)'}")
        print(f"✓ cuDNN benchmark: включен")
    
    # Инициализация моделей
    print("Инициализация моделей...")
    detector = FloorPlanDetector(
        backbone=config['model']['backbone'],
        num_classes=config['model']['num_classes']
    ).to(device)
    
    wall_segmenter = WallSegmenter(
        backbone=config['model']['backbone']
    ).to(device)
    
    room_segmenter = RoomSegmenter(
        backbone=config['model']['backbone'],
        num_room_types=6
    ).to(device)
    
    # Torch.compile для ускорения (PyTorch 2.0+)
    if use_torch_compile and hasattr(torch, 'compile') and device.type == 'cuda':
        try:
            print("✓ Компиляция моделей с torch.compile для ускорения...")
            wall_segmenter = torch.compile(wall_segmenter, mode='reduce-overhead')
            room_segmenter = torch.compile(room_segmenter, mode='reduce-overhead')
            print("✓ Модели скомпилированы")
        except Exception as e:
            print(f"⚠ torch.compile недоступен: {e}")
    
    # Подсчет параметров
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Параметры детектора: {count_parameters(detector):,}")
    print(f"Параметры сегментатора стен: {count_parameters(wall_segmenter):,}")
    print(f"Параметры сегментатора комнат: {count_parameters(room_segmenter):,}")
    
    # Оптимизаторы
    detector_optimizer = optim.Adam(
        detector.parameters(),
        lr=config['model']['learning_rate'],
        weight_decay=config['model']['weight_decay']
    )
    
    wall_optimizer = optim.Adam(
        wall_segmenter.parameters(),
        lr=config['model']['learning_rate'],
        weight_decay=config['model']['weight_decay']
    )
    
    room_optimizer = optim.Adam(
        room_segmenter.parameters(),
        lr=config['model']['learning_rate'],
        weight_decay=config['model']['weight_decay']
    )
    
    # Loss функции
    wall_criterion = CombinedLoss(num_classes=3)  # фон, partition, bearing
    room_criterion = CombinedLoss(num_classes=7)  # фон + 6 типов комнат
    
    # Загрузка датасета
    data_config = config['data']
    train_dir = data_config['train_dir']
    val_dir = data_config['val_dir']
    
    # Проверка существования датасета
    if not Path(train_dir).exists():
        print(f"⚠️  Директория с данными не найдена: {train_dir}")
        print("Создайте структуру:")
        print(f"  {train_dir}/images/")
        print(f"  {train_dir}/annotations/")
        print(f"  {val_dir}/images/")
        print(f"  {val_dir}/annotations/")
        print("\nИли используйте LLM-подход без обучения:")
        print("  python src/inference_llm.py --image plan.png")
        return
    
    # Создание датасетов с оптимизациями
    cache_masks = data_config.get('cache_masks', True)  # Кэширование масок
    preload_images = data_config.get('preload_images', False)  # Предзагрузка (для маленьких датасетов)
    
    train_dataset = FloorPlanDataset(
        data_dir=train_dir,
        split="train",
        image_size=tuple(data_config['image_size']),
        transform=get_train_transforms(),
        normalize=data_config['normalize'],
        cache_masks=cache_masks,
        preload_images=preload_images and len(Path(train_dir).glob("images/*")) < 100  # Только для маленьких
    )
    
    val_dataset = FloorPlanDataset(
        data_dir=val_dir,
        split="val",
        image_size=tuple(data_config['image_size']),
        transform=get_val_transforms(),
        normalize=data_config['normalize'],
        cache_masks=cache_masks,
        preload_images=preload_images and len(Path(val_dir).glob("images/*")) < 50
    )
    
    # DataLoaders
    batch_size = config['model']['batch_size']
    gradient_accumulation = config['model'].get('gradient_accumulation_steps', 1)
    
    # Оптимизация DataLoader для максимальной производительности CUDA
    import multiprocessing
    
    # Специальная оптимизация для малых GPU (RTX 3050 Laptop)
    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if device.type == 'cuda' else 0
    if gpu_memory_gb <= 4.5:  # RTX 3050 Laptop и подобные
        # Меньше воркеров для экономии системной памяти
        num_workers = min(2, multiprocessing.cpu_count())
        prefetch_factor = 1  # Меньше предзагрузки
    else:
        # Для больших GPU используем больше воркеров
        num_workers = min(8, multiprocessing.cpu_count())
        prefetch_factor = 2
    
    persistent_workers = num_workers > 0
    pin_memory = device.type == 'cuda'  # pin_memory ускоряет передачу данных на CUDA
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=True  # Убираем последний неполный батч для стабильности
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )
    
    print(f"✓ DataLoader оптимизирован: {num_workers} воркеров, persistent={persistent_workers}")
    
    print(f"✓ Загружено {len(train_dataset)} изображений для обучения")
    print(f"✓ Загружено {len(val_dataset)} изображений для валидации")
    
    # Обучение
    num_epochs = config['model']['num_epochs']
    checkpoint_dir = Path(config['output']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # История обучения
    history = {
        'train': {'loss': [], 'mean_iou': [], 'pixel_accuracy': []},
        'val': {'loss': [], 'mean_iou': [], 'pixel_accuracy': []}
    }
    
    best_val_iou = 0.0
    
    print("\n" + "="*70)
    print("Начало обучения")
    print("="*70)
    
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 70)
        
        # Обучение сегментатора стен
        train_metrics_wall = train_segmenter(
            wall_segmenter,
            train_loader,
            wall_optimizer,
            wall_criterion,
            device,
            epoch,
            gradient_accumulation,
            use_mixed_precision
        )
        
        # Валидация сегментатора стен
        val_metrics_wall = validate_segmenter(
            wall_segmenter,
            val_loader,
            wall_criterion,
            device,
            epoch,
            use_mixed_precision
        )
        
        # Обучение сегментатора комнат
        train_metrics_room = train_segmenter(
            room_segmenter,
            train_loader,
            room_optimizer,
            room_criterion,
            device,
            epoch,
            gradient_accumulation,
            use_mixed_precision
        )
        
        # Валидация сегментатора комнат
        val_metrics_room = validate_segmenter(
            room_segmenter,
            val_loader,
            room_criterion,
            device,
            epoch,
            use_mixed_precision
        )
        
        # Вывод метрик
        print(f"Стены - Train Loss: {train_metrics_wall['loss']:.4f}, "
              f"Val Loss: {val_metrics_wall['loss']:.4f}, "
              f"Val mIoU: {val_metrics_wall.get('mean_iou', 0):.4f}")
        
        print(f"Комнаты - Train Loss: {train_metrics_room['loss']:.4f}, "
              f"Val Loss: {val_metrics_room['loss']:.4f}, "
              f"Val mIoU: {val_metrics_room.get('mean_iou', 0):.4f}")
        
        # Сохранение истории
        history['train']['loss'].append((train_metrics_wall['loss'] + train_metrics_room['loss']) / 2)
        history['val']['loss'].append((val_metrics_wall['loss'] + val_metrics_room['loss']) / 2)
        history['train']['mean_iou'].append((train_metrics_wall.get('mean_iou', 0) + train_metrics_room.get('mean_iou', 0)) / 2)
        history['val']['mean_iou'].append((val_metrics_wall.get('mean_iou', 0) + val_metrics_room.get('mean_iou', 0)) / 2)
        
        # Сохранение лучшей модели
        current_val_iou = (val_metrics_wall.get('mean_iou', 0) + val_metrics_room.get('mean_iou', 0)) / 2
        if current_val_iou > best_val_iou:
            best_val_iou = current_val_iou
            checkpoint = {
                'epoch': epoch,
                'wall_segmenter_state_dict': wall_segmenter.state_dict(),
                'room_segmenter_state_dict': room_segmenter.state_dict(),
                'wall_optimizer_state_dict': wall_optimizer.state_dict(),
                'room_optimizer_state_dict': room_optimizer.state_dict(),
                'best_val_iou': best_val_iou,
                'config': config
            }
            torch.save(checkpoint, checkpoint_dir / 'best_model.pth')
            print(f"✓ Сохранена лучшая модель (Val mIoU: {best_val_iou:.4f})")
        
        # Периодическое сохранение
        if epoch % 10 == 0:
            checkpoint = {
                'epoch': epoch,
                'wall_segmenter_state_dict': wall_segmenter.state_dict(),
                'room_segmenter_state_dict': room_segmenter.state_dict(),
                'wall_optimizer_state_dict': wall_optimizer.state_dict(),
                'room_optimizer_state_dict': room_optimizer.state_dict(),
                'val_iou': current_val_iou,
                'config': config
            }
            torch.save(checkpoint, checkpoint_dir / f'checkpoint_epoch_{epoch}.pth')
    
    # Сохранение финальной модели
    final_checkpoint = {
        'epoch': num_epochs,
        'wall_segmenter_state_dict': wall_segmenter.state_dict(),
        'room_segmenter_state_dict': room_segmenter.state_dict(),
        'wall_optimizer_state_dict': wall_optimizer.state_dict(),
        'room_optimizer_state_dict': room_optimizer.state_dict(),
        'best_val_iou': best_val_iou,
        'history': history,
        'config': config
    }
    torch.save(final_checkpoint, checkpoint_dir / 'final_model.pth')
    
    # Сохранение истории
    with open(checkpoint_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*70)
    print(f"Обучение завершено!")
    print(f"Лучшая Val mIoU: {best_val_iou:.4f}")
    print(f"Модели сохранены в: {checkpoint_dir}")
    print("="*70)


if __name__ == "__main__":
    main()

