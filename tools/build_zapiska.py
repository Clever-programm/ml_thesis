"""Пояснительная записка. Числа берутся только из файлов прогонов."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document

from tools.doc_style import (
    add_code_table,
    add_figure,
    add_formula,
    add_heading1,
    add_heading2,
    add_paragraph,
    add_table,
    add_toc,
    add_where,
    comma,
    extract_def,
    slice_lines,
    math_run,
    math_sub,
    new_document,
    percent,
    plural,
    read_lines,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "kursovaya_zapiska.docx"
STYLE = ROOT / "outputs" / "style" / "metrics.json"
RECIPE = ROOT / "outputs" / "recipe" / "metrics.json"
GENERATIONS = ROOT / "outputs" / "recipe" / "generations.json"
SONG = ROOT / "outputs" / "language" / "song_experiment.json"
OLLAMA = ROOT / "outputs" / "language" / "ollama_compare.json"
MODELFILE = ROOT / "outputs" / "language" / "modelfile_test.json"


def load(path: Path):
    if not path.exists():
        raise SystemExit(f"Нет результатов прогона: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def model_by_key(style: dict, key: str) -> dict:
    for item in style["models"]:
        if item["key"] == key:
            return item
    raise KeyError(key)


def best_model(style: dict) -> dict:
    return max(style["models"], key=lambda item: (item["val_macro_f1"], item["val_accuracy_at_best"]))


def persona_note(modelfile: dict) -> str:
    texts = [item["response"] for item in modelfile["probes"]]

    def present(token: str) -> str:
        indexes = [str(index) for index, text in enumerate(texts, start=1) if token in text.lower()]
        return ", ".join(indexes) if indexes else "ни в одном"

    return (
        f"Оборот «пу-пу-пу» есть в ответах {present('пу-пу-пу')}, «едренматрен» – в ответах {present('едренматрен')}, "
        f"имя Сидорович – в ответах {present('сидорович')}. "
        "Правило вставлять оборот после каждого четвёртого слова не выполняется: в третьем ответе его нет совсем, "
        "а концовка «едренматрен» стоит не у каждого предложения."
    )


def early_stop_note(style: dict) -> str:
    stopped = [item["key"] for item in style["models"] if item["epochs_ran"] < 40]
    if not stopped:
        return (
            "Ни одна голова не остановилась раньше 40 эпох: проверочная потеря к концу цикла всё ещё была наименьшей, "
            "поэтому сохранены веса последней эпохи. Трёх подряд увеличений этой потери внутри предела не было."
        )
    return (
        "Раньше предела остановились "
        + ", ".join(stopped)
        + ": проверочная потеря росла три эпохи подряд. В файл весов записана эпоха с наименьшей проверочной потерей."
    )


def confusion_note(style: dict) -> str:
    best = best_model(style)
    pairs = []
    for i, row in enumerate(best["confusion_matrix"]):
        for j, value in enumerate(row):
            if i != j and value:
                pairs.append((value, best["class_names_ru"][i], best["class_names_ru"][j]))
    pairs.sort(reverse=True)
    shown = ", ".join(f"«{true}» → «{pred}» ({count})" for count, true, pred in pairs[:3])
    return f"Наиболее частые промахи матрицы: {shown}."


def class_counts() -> list[tuple[str, int]]:
    root = ROOT / "data" / "architectural_styles"
    labels = {
        "gothic": "готика",
        "baroque": "барокко",
        "neoclassical": "классицизм",
        "art_nouveau": "модерн",
        "constructivism": "конструктивизм",
        "brutalism": "брутализм",
    }
    rows = []
    for key, title in labels.items():
        folder = root / key
        count = len(list(folder.glob("*.jpg"))) if folder.exists() else 0
        rows.append((title, count))
    return rows


def sources() -> list[str]:
    return [
        "LeCun Y. Deep learning / Y. LeCun, Y. Bengio, G. Hinton // Nature. – 2015. – Vol. 520, No. 7553. – P. 436–444.",
        "Goodfellow I. Deep Learning / I. Goodfellow, Y. Bengio, A. Courville. – Cambridge : MIT Press, 2016. – 800 p.",
        "Simonyan K. Very Deep Convolutional Networks for Large-Scale Image Recognition / K. Simonyan, A. Zisserman // International Conference on Learning Representations. – 2015.",
        "Sandler M. MobileNetV2: Inverted Residuals and Linear Bottlenecks / M. Sandler, A. Howard, M. Zhu [и др.] // Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. – 2018. – P. 4510–4520.",
        "Tan M. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks / M. Tan, Q. V. Le // Proceedings of the 36th International Conference on Machine Learning. – 2019. – P. 6105–6114.",
        "Chollet F. Xception: Deep Learning with Depthwise Separable Convolutions / F. Chollet // Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. – 2017. – P. 1251–1258.",
        "Deng J. ImageNet: A Large-Scale Hierarchical Image Database / J. Deng, W. Dong, R. Socher [и др.] // Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. – 2009. – P. 248–255.",
        "Pan S. J. A Survey on Transfer Learning / S. J. Pan, Q. Yang // IEEE Transactions on Knowledge and Data Engineering. – 2010. – Vol. 22, No. 10. – P. 1345–1359.",
        "Yosinski J. How transferable are features in deep neural networks? / J. Yosinski, J. Clune, Y. Bengio, H. Lipson // Advances in Neural Information Processing Systems. – 2014. – Vol. 27. – P. 3320–3328.",
        "Hochreiter S. Long Short-Term Memory / S. Hochreiter, J. Schmidhuber // Neural Computation. – 1997. – Vol. 9, No. 8. – P. 1735–1780.",
        "Vaswani A. Attention Is All You Need / A. Vaswani, N. Shazeer, N. Parmar [и др.] // Advances in Neural Information Processing Systems. – 2017. – Vol. 30. – P. 5998–6008.",
        "Ollama [Электронный ресурс]. – URL: https://ollama.com/ (дата обращения: 05.12.2026).",
        "Hu E. J. LoRA: Low-Rank Adaptation of Large Language Models / E. J. Hu, Y. Shen, P. Wallis [и др.] // International Conference on Learning Representations. – 2022.",
        "Wikimedia Commons [Электронный ресурс]. – URL: https://commons.wikimedia.org/ (дата обращения: 05.12.2026).",
        "Paszke A. PyTorch: An Imperative Style, High-Performance Deep Learning Library / A. Paszke, S. Gross, F. Massa [и др.] // Advances in Neural Information Processing Systems. – 2019. – Vol. 32.",
        "Трансферное обучение. Методический блокнот курса [Электронный ресурс]. – URL: https://colab.research.google.com/drive/1Oz2a46HKGszYkA1Kx5T0tV3oABXSL6Ld (дата обращения: 05.12.2026).",
        "Некрасов Н. А. Коробейники [Электронный ресурс] // Викитека. – URL: https://ru.wikisource.org/wiki/Коробейники_(Некрасов) (дата обращения: 05.12.2026).",
        "AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru [Электронный ресурс] // Hugging Face. – URL: https://huggingface.co/AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru (дата обращения: 05.12.2026).",
        "d0rj/rut5-base-summ [Электронный ресурс] // Hugging Face. – URL: https://huggingface.co/d0rj/rut5-base-summ (дата обращения: 05.12.2026).",
        "corbt/all-recipes [Электронный ресурс] // Hugging Face. – URL: https://huggingface.co/datasets/corbt/all-recipes (дата обращения: 05.12.2026).",
    ]


def title_page(document: Document) -> None:
    add_paragraph(document, "", "ГОСТ минобр")
    add_paragraph(document, "РАСЧЕТНО-ПОЯСНИТЕЛЬНАЯ ЗАПИСКА", "ГОСТ ТитЗаг")
    add_paragraph(document, "к курсовой работе", "ГОСТ ТитТем (титульный к курсовому проекту....по курсу...)")
    topic = (
        "Разработка системы классификации архитектурного стиля здания методом "
        "трансферного обучения совместно с моделью глубокого обучения для генерации "
        "пошаговых кулинарных инструкций"
    )
    add_paragraph(document, topic, "ГОСТ ТитТем (титульный к курсовому проекту....по курсу...)")
    add_paragraph(document, "по курсу Машинное и глубокое обучение", "ГОСТ ТитТем (титульный к курсовому проекту....по курсу...)")
    add_paragraph(document, "")
    add_paragraph(document, "Руководитель работы _______________________________ Бочкарев А.В.")
    add_paragraph(document, "Студент Царегородцев И.Д.", "ГОСТ ТитТекст v0.2")
    add_paragraph(document, "Группа 3-ИАИТ-119", "ГОСТ ТитТекст v0.2")
    add_paragraph(document, "Срок выполнения____________________________________", "ГОСТ ТитТекст v0.2")
    add_paragraph(document, "Проект (работа) защищена на оценку ___________________")
    for _ in range(6):
        add_paragraph(document, "")
    add_paragraph(document, "г. Самара 2025 - 2026 уч.год")


def abstract(document: Document, style: dict, recipe: dict) -> None:
    add_heading_unref(document, "Реферат")
    best = best_model(style)
    add_paragraph(
        document,
        "Курсовая работа СТРАНИЦЫ, РИСУНКИ, ТАБЛИЦЫ, ИСТОЧНИКИ, ПРИЛОЖЕНИЯ.",
    )
    add_paragraph(document, "")
    add_paragraph(
        document,
        "ТРАНСФЕРНОЕ ОБУЧЕНИЕ, АРХИТЕКТУРНЫЙ СТИЛЬ, XCEPTION, ДЛИННАЯ КРАТКОВРЕМЕННАЯ ПАМЯТЬ, КУЛИНАРНАЯ ИНСТРУКЦИЯ, ЯЗЫКОВАЯ МОДЕЛЬ",
    )
    add_paragraph(document, "")
    add_paragraph(
        document,
        "Целью курсовой работы является разработка системы, которая по фотографии относит здание к архитектурному стилю, и отдельной глубокой рекуррентной модели, которая по названию блюда и списку ингредиентов порождает пошаговую кулинарную инструкцию.",
    )
    add_paragraph(
        document,
        "Для достижения цели собрана выборка фотографий шести стилей, сопоставлены четыре свёрточные сети с замороженным признаковым стволом, выполнены инференс готовых языковых моделей и сборка LSTM с нуля на корпусе коротких рецептов.",
    )
    add_paragraph(
        document,
        "В работе использованы трансферное обучение сетей Xception, MobileNetV2, EfficientNetB0 и VGG16, локальный инференс моделей gemma3, qwen3 и deepseek-r1, а также трёхслойная LSTM на библиотеке PyTorch.",
    )
    add_paragraph(
        document,
        "В первой части работы рассмотрены свёрточные и языковые модели, связь трансферного обучения с дообучением, настройка модели файлом modelfile и дообучение по примерам JSONL.",
    )
    add_paragraph(
        document,
        f"Во второй части собран датасет, обучены четыре классификатора и сравнены готовые языковые модели. Наибольшая макроусреднённая F1 на проверочной выборке у модели {best['key']} составила {comma(best['val_macro_f1'], 3)}.",
    )
    add_paragraph(
        document,
        f"В третьей части обучена трёхслойная LSTM. На лучшей эпохе проверочная перплексия равна {comma(recipe['val_perplexity_at_best'], 2)}. Сохранены веса, графики обучения и примеры генерации.",
    )


def add_heading_unref(document: Document, text: str) -> None:
    document.add_page_break()
    add_paragraph(document, text, "_Реф")


def introduction(document: Document) -> None:
    add_heading1(document, "Введение")
    add_paragraph(
        document,
        "Глубокое обучение строит иерархию признаков: на фотографии от краёв к силуэту здания, на тексте от слов к шагу инструкции. Обзор подхода дан у Лекуна, Бенжио и Хинтона [1].",
    )
    add_paragraph(
        document,
        "Тема соединяет две постановки. Стиль здания узнаётся переносом признаков, уже выученных на большой коллекции изображений: своих кадров мало, и сеть с нуля запоминает фон. Пошаговая инструкция готовится отдельной рекуррентной сетью, собранной в коде. Оба режима изложены у Гудфеллоу, Бенжио и Курвилля [2]. Готовые языковые модели в этой работе не дообучаются: сравниваются их ответы и файл настроек. Для стиля основной величиной взята макроусреднённая F1, для рецепта – перплексия. Числа взяты из сохранённых прогонов на локальной видеокарте NVIDIA GeForce RTX 3090 Ti.",
    )
    add_paragraph(
        document,
        "Таким образом, данная курсовая работа направлена на разработку системы классификации архитектурного стиля здания методом трансферного обучения совместно с моделью глубокого обучения для генерации пошаговых кулинарных инструкций.",
    )


def chapter1(document: Document) -> None:
    add_heading1(document, "1 Глубокое обучение и работа с готовыми моделями")
    add_heading2(document, "1.1 Свёрточные сети, использованные в работе")
    add_paragraph(
        document,
        "VGG16 набирает поле зрения стопкой ядер 3×3 [3]. MobileNetV2 заменяет обычную свёртку послойной и поточечной [4]. EfficientNetB0 согласованно меняет глубину, ширину и разрешение [5]. Xception, модель варианта 31, разделяет смешение каналов и пространственный фильтр и принимает кадр 299×299, у трёх остальных сетей вход 224×224 [6]. Все четыре ствола обучены на ImageNet [7].",
    )
    add_heading2(document, "1.2 Трансферное обучение и его связь с дообучением")
    add_paragraph(
        document,
        "Переносятся параметры ствола, а не готовый ответ [8]. Ранние фильтры полезны для фасада, поздние привязаны к классам исходной задачи [9]. Ствол заморожен, обучается один линейный слой на шесть стилей. Дообучение отличалось бы тем, что фильтры ствола продолжили бы обновляться. Признак – среднее последней карты свёртки. У VGG16 в это среднее не входит блок на 4096 чисел. Потеря считается как перекрёстная энтропия по логитам.",
    )
    add_heading2(document, "1.3 Инференс языковой модели и файл настроек")
    add_paragraph(
        document,
        "Собственная модель третьей главы – трёхслойная LSTM: ячейка памяти пропускает градиент через много шагов [10]. Готовые большие модели чаще устроены на внимании и здесь только отвечают на запрос [11]. Локальный инференс выполняет Ollama [12]. Файл modelfile задаёт роль и температуру и не меняет матрицы весов.",
    )
    add_heading2(document, "1.4 Дообучение по файлам JSONL")
    add_paragraph(
        document,
        "Настоящее дообучение меняет веса. Адаптация низкого ранга оставляет исходную матрицу замороженной и добавляет произведение двух узких матриц [13]. Примеры для такого шага хранят построчно в JSONL: в строке лежат инструкция и ожидаемый ответ, потеря считается по токенам ответа. В приложенном блокноте этого раздела нет, поэтому прогон LoRA не выполнялся и кривые не выдумывались.",
    )
    add_heading2(document, "1.5 Выводы")
    add_paragraph(
        document,
        "Для стиля выбран перенос замороженного ствола и новой головы. Модели gemma3, qwen3 и deepseek-r1 остаются в режиме инференса. Пошаговый рецепт учит отдельная LSTM, собранная с нуля.",
    )


def chapter2(document: Document, style: dict, song: dict, ollama: list, modelfile: dict) -> None:
    add_heading1(document, "2 Трансферное обучение моделей")
    add_heading2(document, "2.1 Сбор данных для датасета компьютерного зрения")
    add_paragraph(
        document,
        f"Архив собран с Wikimedia Commons [14]: шесть стилей по 70 кадров, длинная сторона не больше 320 пикселей. Поиск шумный, в класс попадают фрагменты и чужие фасады. Разбиение стратифицировано, доля проверки 0,3, начальное значение 123: {style['train_images']} обучающих и {style['val_images']} проверочных кадров. Код написан на PyTorch [15]. Обучение шло на {style['gpu']}.",
    )
    add_heading2(document, "2.2 Трансферное обучение модели Xception")
    best = best_model(style)
    add_paragraph(
        document,
        "Вариант 31 назначает Xception [16]. Рядом по тому же протоколу обучены MobileNetV2, EfficientNetB0 и VGG16: ствол заморожен, голова линейная, Adam с шагом 0,001, пакет 64, не больше 40 эпох. В веса пишется эпоха с наименьшей проверочной потерей. "
        + early_stop_note(style),
    )
    add_paragraph(document, "Проверочные величины четырёх голов сведены в таблице 2.1.")
    add_table(
        document,
        "2.1",
        "Проверочное качество четырёх перенесённых сетей",
        ["Модель", "Макро-F1", "Точность, %", "Потеря"],
        [
            [
                item["key"],
                comma(item["val_macro_f1"], 4),
                percent(item["val_accuracy_at_best"]),
                comma(item["val_loss_at_best"], 4),
            ]
            for item in style["models"]
        ],
    )
    add_heading2(document, "2.3 Манипуляция параметрами готовых моделей языкового моделирования")
    preferred = song.get("preferred") or {}
    add_paragraph(
        document,
        f"По фрагменту «Коробейников» [17] модель ответа [18] вернула «{song['answer']}». Этот фрагмент входит в строку «{song['sentence']}». Пересказ ruT5 [19] оставлен при минимуме {preferred.get('min_length', 40)} и максимуме {preferred.get('max_length', 60)} токенов: более длинное окно дописывает текст своими словами.",
    )
    add_heading2(document, "2.4 Инференс и дообучение больших языковых моделей")
    totals: dict[str, int] = {}
    score_rows = []
    for row in ollama:
        if row["score"] is None:
            raise SystemExit("В outputs/language/ollama_compare.json не проставлены баллы.")
        totals[row["model"]] = totals.get(row["model"], 0) + int(row["score"])
        score_rows.append([row["model"], row["id"], str(row["score"])])
    for model, total in totals.items():
        score_rows.append([model, "сумма", str(total)])
    add_paragraph(
        document,
        "Сравнивались gemma3:1b, qwen3:1.7b и deepseek-r1:1.5b. На темы промышленности и математики подано по два русских запроса. Балл от 1 до 5 учитывает верность, полноту и русский язык. Суммы приведены в таблице 2.2. Полные ответы лежат в outputs/language/ollama_compare.json.",
    )
    add_table(document, "2.2", "Оценки ответов трёх локальных языковых моделей", ["Модель", "Запрос", "Балл"], score_rows)
    winner = modelfile["base_model"]
    add_paragraph(
        document,
        f"Наибольшая сумма у {winner}. На неё собран файл modelfile из бланка, температура 1,1. "
        + persona_note(modelfile)
        + " Дообучение по JSONL не запускалось: в блокноте нет раздела с корпусом для такого прогона.",
    )
    add_heading2(document, "2.5 Выводы")
    add_paragraph(
        document,
        f"Лучший перенос дала модель {best['key']}: макроусреднённая F1 равна {comma(best['val_macro_f1'], 4)}, точность на эпохе лучшей проверочной потери равна {percent(best['val_accuracy_at_best'])} %. "
        + confusion_note(style)
        + f" Среди готовых языковых моделей по сумме баллов выбрана {winner}. Своя рекуррентная модель обучается в следующей главе.",
    )


def chapter3(document: Document, recipe: dict, generations: list) -> None:
    add_heading1(document, "3 Разработка модели глубокого обучения")
    add_heading2(document, "3.1 Постановка задачи")
    add_paragraph(
        document,
        "Номер варианта – 31. Вторая модель порождает пошаговую кулинарную инструкцию и собрана с нуля, без готовых языковых весов. Между вложением токена и линейным прогнозом стоят три слоя LSTM. Корпус corbt/all-recipes [20] записан по-английски: перевод не делался, чтобы ошибка перевода не попала в потерю. Оставлены рецепты из 3–8 шагов, 3–12 ингредиентов и 40–120 слов, первые 20 000 подходящих строк. Обучающая и проверочная части разделены в отношении 9 к 1 при начальном значении 31.",
    )
    add_heading2(document, "3.2 Выбор гиперпараметров")
    add_paragraph(
        document,
        f"Словарь из {recipe['vocab_size']} токенов собран только по обучающей части. Окно {recipe['seq_len']} токенов, вложение {recipe['emb_dim']}, скрытый размер {recipe['hidden_dim']}, слоёв LSTM {recipe['num_layers']}, dropout {comma(recipe['dropout'], 1)}. Оптимизатор Adam, шаг {recipe['learning_rate']}, пакет {recipe['batch_size']}, градиент обрезается по норме 1. Параметров сети {recipe['parameters']}. Потеря не считается на токенах дополнения. Перплексия равна экспоненте средней проверочной потери.",
    )
    add_heading2(document, "3.3 Результаты")
    add_paragraph(
        document,
        f"Обучение выполнено на {recipe['gpu']}. На эпохе {recipe['best_epoch_by_val_loss']} обучающая потеря равна {comma(recipe['train_loss_at_best'], 3)}, проверочная потеря равна {comma(recipe['val_loss_at_best'], 3)}, проверочная перплексия равна {comma(recipe['val_perplexity_at_best'], 2)}. Обе кривые к этой эпохе ещё снижались, и проверочная потеря оставалась ниже обучающей, поэтому остановка по трём ростам подряд не сработала. Порожденные шаги держат вид списка, но подставляют чужие продукты: запрос про чесночную пасту получает говяжий фарш и чернику.",
    )
    add_heading2(document, "3.4 Выводы")
    add_paragraph(
        document,
        f"Проверочная перплексия {comma(recipe['val_perplexity_at_best'], 2)} меньше размера словаря {recipe['vocab_size']}: сеть использует контекст, но текст нельзя принимать за инструкцию к готовке.",
    )


def conclusion(document: Document, style: dict, recipe: dict, modelfile: dict) -> None:
    add_heading1(document, "Заключение")
    best = best_model(style)
    add_paragraph(
        document,
        "Данная работа была направлена на создание системы классификации архитектурного стиля здания методом трансферного обучения и модели глубокого обучения для генерации пошаговых кулинарных инструкций.",
    )
    add_paragraph(
        document,
        f"В первой главе отделены заморозка ствола, инференс готовой модели и дообучение по JSONL. Численно выполнен только запущенный перенос. Во второй главе лучшей по макроусреднённой F1 стала {best['key']} со значением {comma(best['val_macro_f1'], 4)} и точностью {percent(best['val_accuracy_at_best'])} %. Среди gemma3:1b, qwen3:1.7b и deepseek-r1:1.5b по сумме баллов выбрана {modelfile['base_model']}, на неё собран файл настройки.",
    )
    add_paragraph(
        document,
        f"В третьей главе трёхслойная LSTM обучена с нуля на коротких английских рецептах. На лучшей эпохе проверочная перплексия равна {comma(recipe['val_perplexity_at_best'], 2)}. Продолжения сохраняют вид шагов и остаются фактически ненадёжными. Вместе две модели закрывают тему: одна переносит зрительные признаки на стиль здания, другая порождает последовательность кулинарных действий без готовых языковых весов.",
    )


def bibliography(document: Document) -> None:
    add_heading1(document, "Список использованных источников")
    for index, item in enumerate(sources(), start=1):
        add_paragraph(document, f"{index}. {item}")


def appendices(document: Document, ollama: list) -> None:
    add_heading1(document, "Приложение А. Обучение классификатора архитектурного стиля")
    add_paragraph(
        document,
        "Ниже приведён фрагмент, которым из замороженного ствола берётся признак. Полный сценарий обучения голов лежит в src/style_transfer/train.py.",
    )
    style_src = ROOT / "src" / "style_transfer" / "train.py"
    add_code_table(
        document,
        "А.1",
        "Признак замороженного ствола, файл src/style_transfer/train.py",
        extract_def(style_src, "pooled_features") + [""] + extract_def(style_src, "extract_features"),
        paginate=True,
    )
    add_heading1(document, "Приложение Б. Модель пошаговых кулинарных инструкций")
    add_paragraph(document, "Класс сети и один проход эпохи приведены фрагментами. Полные файлы лежат в src/recipe_lstm.")
    add_code_table(
        document,
        "Б.1",
        "Класс RecipeLSTM, файл src/recipe_lstm/model.py",
        slice_lines(ROOT / "src" / "recipe_lstm" / "model.py", 9, 39),
        paginate=True,
    )
    document.add_page_break()
    add_code_table(
        document,
        "Б.2",
        "Шаг эпохи RecipeLSTM, файл src/recipe_lstm/train.py",
        extract_def(ROOT / "src" / "recipe_lstm" / "train.py", "run_epoch"),
        paginate=True,
    )


def build() -> Document:
    style = load(STYLE)
    recipe = load(RECIPE)
    generations = load(GENERATIONS)
    song = load(SONG)
    ollama = load(OLLAMA)
    modelfile = load(MODELFILE)
    document = new_document()
    title_page(document)
    abstract(document, style, recipe)
    add_heading_unref(document, "Содержание")
    add_toc(document)
    introduction(document)
    chapter1(document)
    chapter2(document, style, song, ollama, modelfile)
    chapter3(document, recipe, generations)
    conclusion(document, style, recipe, modelfile)
    bibliography(document)
    appendices(document, ollama)
    return document


def refresh_in_word(path: Path) -> None:
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    document = word.Documents.Open(str(path))
    document.Fields.Update()
    for index in range(1, document.TablesOfContents.Count + 1):
        document.TablesOfContents(index).Update()
    document.Repaginate()
    pages = document.ComputeStatistics(2)
    figures = 0
    tables = 0
    for paragraph in document.Paragraphs:
        text = paragraph.Range.Text.strip()
        if text.startswith("Рисунок "):
            figures += 1
        if text.startswith("Таблица "):
            tables += 1
    source_count = len(sources())
    appendix_count = 2
    sentence = (
        "Курсовая работа "
        + plural(pages, "страница", "страницы", "страниц")
        + ", "
        + plural(figures, "рисунок", "рисунка", "рисунков")
        + ", "
        + plural(tables, "таблица", "таблицы", "таблиц")
        + ", "
        + plural(source_count, "источник", "источника", "источников")
        + ", "
        + plural(appendix_count, "приложение", "приложения", "приложений")
        + "."
    )
    for paragraph in document.Paragraphs:
        if paragraph.Range.Text.startswith("Курсовая работа СТРАНИЦЫ"):
            paragraph.Range.Text = sentence + "\r"
            break
    document.Fields.Update()
    document.Save()
    document.Close()
    word.Quit()
    print(sentence)


def main() -> None:
    document = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(OUT))
    print("записано", OUT)
    try:
        refresh_in_word(OUT)
    except Exception as exc:
        print("Word не обновил оглавление:", exc)


if __name__ == "__main__":
    main()
