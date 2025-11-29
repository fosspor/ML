#!/bin/bash
# Скрипт для активации виртуального окружения

source venv/bin/activate
echo "✓ Виртуальное окружение активировано"
echo "Python версия: $(python --version)"
echo ""
echo "Для деактивации выполните: deactivate"

