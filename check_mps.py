"""
Скрипт для проверки поддержки MPS на MacBook.
"""

import torch
import sys

def check_mps():
    """Проверка доступности MPS на Apple Silicon."""
    print("=" * 50)
    print("Проверка поддержки Apple Silicon (MPS)")
    print("=" * 50)
    
    # Версия PyTorch
    print(f"\n✓ PyTorch версия: {torch.__version__}")
    
    # Проверка MPS
    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    
    print(f"✓ MPS встроен: {mps_built}")
    print(f"✓ MPS доступен: {mps_available}")
    
    if mps_available:
        print("\n🎉 MPS доступен! Можно использовать GPU на Apple Silicon")
        
        # Тест создания тензора
        try:
            device = torch.device("mps")
            x = torch.randn(5, 3).to(device)
            print(f"✓ Тест создания тензора на MPS: успешно")
            print(f"  Тензор на устройстве: {x.device}")
            
            # Простой тест вычислений
            y = torch.matmul(x, x.t())
            print(f"✓ Тест вычислений на MPS: успешно")
            
            # Информация о памяти (если доступна)
            if hasattr(torch.backends.mps, 'is_available'):
                print(f"\n✓ Готово к обучению на MPS!")
            
        except Exception as e:
            print(f"✗ Ошибка при тестировании MPS: {e}")
            return False
    else:
        print("\n⚠ MPS недоступен")
        print("Возможные причины:")
        print("  1. Не MacBook с Apple Silicon (M1/M2/M3/M4)")
        print("  2. Старая версия PyTorch (< 2.0.0)")
        print("  3. macOS версия < 12.3")
        
        # Проверка CUDA как альтернатива
        if torch.cuda.is_available():
            print(f"\n✓ CUDA доступен как альтернатива")
            print(f"  CUDA версия: {torch.version.cuda}")
            print(f"  Количество GPU: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("\n⚠ CUDA также недоступен, будет использоваться CPU")
    
    print("\n" + "=" * 50)
    
    # Рекомендации
    if mps_available:
        print("\nРекомендации для обучения на M4:")
        print("  • Используйте batch_size: 2-4")
        print("  • Включите mixed_precision: true")
        print("  • Используйте gradient_accumulation_steps: 2-4")
        print("\nЗапуск обучения:")
        print("  python train.py --config config.yaml --device mps")
    else:
        print("\nАльтернативы:")
        print("  1. Используйте LLM-подход (без обучения):")
        print("     python src/inference_llm.py --image plan.png")
        print("  2. Обучение на CPU (медленнее):")
        print("     python train.py --config config.yaml --device cpu")
    
    return mps_available


if __name__ == "__main__":
    try:
        available = check_mps()
        sys.exit(0 if available else 1)
    except Exception as e:
        print(f"\n✗ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

