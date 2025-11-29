"""
Инференс через Vision-Language Model (LLM) без обучения.
Использует готовые модели: GPT-4V, Claude, или локальные модели.
"""

import argparse
import json
import base64
from pathlib import Path
from typing import Dict, Optional
import os

from src.processing.geometry_normalizer import GeometryNormalizer
from src.processing.json_generator import JSONGenerator


class LLMFloorPlanAnalyzer:
    """
    Анализатор планировок через Vision-Language Model.
    Не требует обучения - использует готовые мультимодальные LLM.
    """
    
    def __init__(
        self,
        api_type: str = "openai",  # openai, anthropic, local
        model_name: str = "gpt-4-vision-preview",
        api_key: Optional[str] = None,
        schema_path: str = "floorplan_schema.json"
    ):
        self.api_type = api_type
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        
        self.json_generator = JSONGenerator(schema_path=schema_path)
        self.normalizer = GeometryNormalizer()
        
        # Инициализация клиента API
        if api_type == "openai":
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("Установите openai: pip install openai")
        elif api_type == "anthropic":
            try:
                from anthropic import Anthropic
                self.client = Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("Установите anthropic: pip install anthropic")
        else:
            self.client = None
    
    def encode_image(self, image_path: str) -> str:
        """Кодирование изображения в base64."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def load_prompt(self) -> str:
        """Загрузка промпта из файла."""
        prompt_path = Path("ai_architect_prompt.md")
        if prompt_path.exists():
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            # Базовый промпт, если файл не найден
            return """Ты — экспертный AI-помощник по архитектуре. 
            Проанализируй изображение планировки и верни JSON в формате из floorplan_schema.json.
            Найди стены (несущие и перегородки), двери, окна, комнаты, мебель.
            Все координаты должны быть нормализованы в диапазон [0, 1]."""
    
    def analyze_with_openai(self, image_path: str) -> Dict:
        """Анализ через OpenAI GPT-4V."""
        prompt = self.load_prompt()
        
        # Кодирование изображения
        base64_image = self.encode_image(image_path)
        
        # Запрос к API
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt + "\n\nВерни ТОЛЬКО JSON, без пояснений и комментариев."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=4000,
            response_format={"type": "json_object"} if "json" in self.model_name.lower() else None
        )
        
        # Извлечение JSON из ответа
        result_text = response.choices[0].message.content
        
        # Очистка ответа (удаление markdown блоков, если есть)
        result_text = result_text.strip()
        if result_text.startswith("```json"):
            result_text = result_text[7:]
        if result_text.startswith("```"):
            result_text = result_text[3:]
        if result_text.endswith("```"):
            result_text = result_text[:-3]
        result_text = result_text.strip()
        
        # Парсинг JSON
        try:
            result = json.loads(result_text)
            return result
        except json.JSONDecodeError as e:
            print(f"Ошибка парсинга JSON: {e}")
            print(f"Ответ модели: {result_text[:500]}")
            raise
    
    def analyze_with_anthropic(self, image_path: str) -> Dict:
        """Анализ через Anthropic Claude."""
        prompt = self.load_prompt()
        
        # Чтение изображения
        with open(image_path, "rb") as image_file:
            image_data = image_file.read()
        
        # Запрос к API
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=4000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64.b64encode(image_data).decode('utf-8')
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt + "\n\nВерни ТОЛЬКО JSON, без пояснений и комментариев."
                        }
                    ]
                }
            ]
        )
        
        # Извлечение JSON
        result_text = message.content[0].text
        
        # Очистка ответа
        result_text = result_text.strip()
        if result_text.startswith("```json"):
            result_text = result_text[7:]
        if result_text.startswith("```"):
            result_text = result_text[3:]
        if result_text.endswith("```"):
            result_text = result_text[:-3]
        result_text = result_text.strip()
        
        # Парсинг JSON
        try:
            result = json.loads(result_text)
            return result
        except json.JSONDecodeError as e:
            print(f"Ошибка парсинга JSON: {e}")
            print(f"Ответ модели: {result_text[:500]}")
            raise
    
    def analyze(self, image_path: str) -> Dict:
        """
        Анализ изображения планировки через LLM.
        
        Args:
            image_path: Путь к изображению планировки
            
        Returns:
            JSON-структура с описанием планировки
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Изображение не найдено: {image_path}")
        
        print(f"Анализ изображения через {self.api_type} ({self.model_name})...")
        
        if self.api_type == "openai":
            result = self.analyze_with_openai(image_path)
        elif self.api_type == "anthropic":
            result = self.analyze_with_anthropic(image_path)
        else:
            raise ValueError(f"Неподдерживаемый тип API: {self.api_type}")
        
        # Валидация и постобработка результата
        result = self._postprocess_result(result)
        
        return result
    
    def _postprocess_result(self, result: Dict) -> Dict:
        """Постобработка результата: валидация и нормализация."""
        # Убеждаемся, что bounds нормализованы
        if "geometry2d" in result and "bounds" in result["geometry2d"]:
            result["geometry2d"]["bounds"] = [0.0, 0.0, 1.0, 1.0]
        
        # Проверка, что все координаты в диапазоне [0, 1]
        # (можно добавить автоматическую нормализацию, если нужно)
        
        return result


def main():
    parser = argparse.ArgumentParser(description='Анализ планировки через Vision-Language Model')
    parser.add_argument('--image', type=str, required=True, help='Путь к изображению планировки')
    parser.add_argument('--output', type=str, default='output.json', help='Путь для сохранения JSON')
    parser.add_argument('--api', type=str, default='openai', choices=['openai', 'anthropic'], 
                       help='Тип API (openai/anthropic)')
    parser.add_argument('--model', type=str, default=None, 
                       help='Название модели (по умолчанию: gpt-4-vision-preview для OpenAI, claude-3-opus-20240229 для Anthropic)')
    parser.add_argument('--api-key', type=str, default=None, 
                       help='API ключ (или используйте переменные окружения OPENAI_API_KEY/ANTHROPIC_API_KEY)')
    parser.add_argument('--schema', type=str, default='floorplan_schema.json', 
                       help='Путь к JSON-схеме')
    
    args = parser.parse_args()
    
    # Выбор модели по умолчанию
    if args.model is None:
        if args.api == "openai":
            args.model = "gpt-4-vision-preview"
        elif args.api == "anthropic":
            args.model = "claude-3-opus-20240229"
    
    # Инициализация анализатора
    analyzer = LLMFloorPlanAnalyzer(
        api_type=args.api,
        model_name=args.model,
        api_key=args.api_key,
        schema_path=args.schema
    )
    
    # Анализ
    try:
        result = analyzer.analyze(args.image)
        
        # Сохранение результата
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Результат сохранен в: {args.output}")
        
    except Exception as e:
        print(f"✗ Ошибка: {e}")
        raise


if __name__ == "__main__":
    main()

