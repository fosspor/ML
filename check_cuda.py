"""
Скрипт для проверки поддержки CUDA на системе.
"""

import torch
import sys

def check_cuda():
    """Проверка доступности CUDA на системе."""
    print("=" * 50)
    print("Проверка поддержки NVIDIA CUDA")
    print("=" * 50)
    
    # Версия PyTorch
    print(f"\n✓ PyTorch версия: {torch.__version__}")
    
    # Проверка CUDA
    cuda_available = torch.cuda.is_available()
    cuda_built = torch.version.cuda is not None
    
    print(f"✓ CUDA встроен в PyTorch: {cuda_built}")
    print(f"✓ CUDA доступен: {cuda_available}")
    
    if cuda_available:
        print("\n🎉 CUDA доступен! Можно использовать NVIDIA GPU")
        
        # Информация о GPU
        gpu_count = torch.cuda.device_count()
        print(f"\n✓ Количество GPU: {gpu_count}")
        
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_props = torch.cuda.get_device_properties(i)
            gpu_memory = gpu_props.total_memory / 1024**3
            
            print(f"\n  GPU {i}: {gpu_name}")
            print(f"    CUDA версия: {torch.version.cuda}")
            print(f"    Compute Capability: {gpu_props.major}.{gpu_props.minor}")
            print(f"    Память: {gpu_memory:.2f} GB")
            print(f"    Мультипроцессоры: {gpu_props.multi_processor_count}")
            
            # Тест создания тензора
            try:
                device = torch.device(f"cuda:{i}")
                x = torch.randn(1000, 1000).to(device)
                y = torch.matmul(x, x.t())
                print(f"    ✓ Тест вычислений: успешно")
                
                # Проверка памяти
                allocated = torch.cuda.memory_allocated(i) / 1024**2
                reserved = torch.cuda.memory_reserved(i) / 1024**2
                print(f"    Память выделена: {allocated:.2f} MB")
                print(f"    Память зарезервирована: {reserved:.2f} MB")
                
            except Exception as e:
                print(f"    ✗ Ошибка при тестировании GPU {i}: {e}")
                return False
        
        print(f"\n✓ Готово к обучению на CUDA!")
        
        # Рекомендации по batch size
        if gpu_count > 0:
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"\nРекомендации для вашего GPU ({gpu_memory:.1f} GB):")
            if gpu_memory >= 24:
                print("  • batch_size: 16-32")
            elif gpu_memory >= 16:
                print("  • batch_size: 12-16")
            elif gpu_memory >= 12:
                print("  • batch_size: 8-12")
            elif gpu_memory >= 8:
                print("  • batch_size: 4-8")
            else:
                print("  • batch_size: 2-4")
            print("  • mixed_precision: true (рекомендуется)")
            print("  • use_torch_compile: true (рекомендуется)")
        
    else:
        print("\n⚠ CUDA недоступен")
        print("Возможные причины:")
        print("  1. Нет NVIDIA GPU в системе")
        print("  2. Не установлены драйверы NVIDIA")
        print("  3. PyTorch собран без поддержки CUDA")
        print("  4. Несовместимая версия CUDA")
        
        # Проверка установки CUDA
        if cuda_built:
            print(f"\n  PyTorch собран с CUDA {torch.version.cuda}")
            print("  Но CUDA runtime недоступен. Проверьте:")
            print("    1. Установлены ли драйверы NVIDIA: nvidia-smi")
            print("    2. Совместима ли версия CUDA")
        else:
            print("\n  PyTorch собран БЕЗ поддержки CUDA")
            print("  Переустановите PyTorch с поддержкой CUDA:")
            print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    
    print("\n" + "=" * 50)
    
    # Рекомендации
    if cuda_available:
        print("\nЗапуск обучения:")
        print("  python train.py --config config.yaml --device cuda")
        print("\nИли автоматический выбор (CUDA будет выбран автоматически):")
        print("  python train.py --config config.yaml")
    else:
        print("\nАльтернативы:")
        print("  1. Используйте LLM-подход (без обучения):")
        print("     python src/inference_llm.py --image plan.png")
        print("  2. Обучение на CPU (медленнее):")
        print("     python train.py --config config.yaml --device cpu")
    
    return cuda_available


if __name__ == "__main__":
    try:
        available = check_cuda()
        sys.exit(0 if available else 1)
    except Exception as e:
        print(f"\n✗ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

