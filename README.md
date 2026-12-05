# Курсовая, вариант 31

Классификация архитектурного стиля здания переносом признаков ImageNet и отдельная LSTM, которая порождает пошаговую кулинарную инструкцию. Обучение рассчитано на локальную NVIDIA GeForce RTX 3090 Ti. Без CUDA скрипты останавливаются.

## Подготовка

Из корня репозитория, Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`torch` в `requirements.txt` закреплён как `2.11.0+cu128`. Эту сборку ставит индекс cu128 из первой строки файла. Обычный индекс PyPI подставляет другую сборку, и обучение на 3090 Ti с ней не запускается.

Архив фотографий уже лежит в `datasets/architectural_styles.zip`. Повторный сбор:

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.collect_dataset --per-class 70
```

## Обучение классификатора стиля

```powershell
.\.venv\Scripts\python.exe -m src.style_transfer.train
```

Скрипт распаковывает архив, замораживает стволы VGG16, MobileNetV2, EfficientNetB0 и Xception и обучает линейные головы. Веса голов пишутся в `weights/style`, метрики и графики – в `outputs/style`.

## Обучение модели рецептов

```powershell
.\.venv\Scripts\python.exe -m src.recipe_lstm.prepare --limit 20000
.\.venv\Scripts\python.exe -m src.recipe_lstm.train
.\.venv\Scripts\python.exe -m src.recipe_lstm.generate
```

`prepare` читает поток `corbt/all-recipes` и сохраняет короткие рецепты в `datasets/recipes_subset.jsonl`. Обучение трёхслойной LSTM идёт только на GPU. Веса – `weights/recipe/recipe_lstm.pt`.

Свой запрос:

```powershell
.\.venv\Scripts\python.exe -m src.recipe_lstm.generate --title "tomato omelette" --ingredients "2 eggs" "1 tomato" "salt" "butter"
```

## Языковые задания

Вопрос по фрагменту «Коробейников» и перебор длины пересказа:

```powershell
.\.venv\Scripts\python.exe -m src.language.song_experiment
```

Сравнение `gemma3:1b`, `qwen3:1.7b` и `deepseek-r1:1.5b` требует установленную Ollama и уже загруженные модели:

```powershell
ollama pull gemma3:1b
ollama pull qwen3:1.7b
ollama pull deepseek-r1:1.5b
.\.venv\Scripts\python.exe -m src.language.ollama_compare
```

В `outputs/language/ollama_compare.json` у каждого ответа стоит поле `score`. Его проставляет человек после чтения: целое от 1 до 5 по фактической верности, полноте и русскому языку. Затем собирается модель с файлом настройки из бланка:

```powershell
.\.venv\Scripts\python.exe -m src.language.modelfile_probe
```

Скрипт берёт модель с наибольшей суммой баллов, пишет `outputs/language/modelfile.txt` и проверяет роль тремя нейтральными вопросами.

## Пояснительная записка

После прогонов:

```powershell
.\.venv\Scripts\python.exe -m tools.build_zapiska
```

Текст собирается в `docs/kursovaya_zapiska.docx` из файлов `outputs`. Числа в записку не вписываются вручную.
