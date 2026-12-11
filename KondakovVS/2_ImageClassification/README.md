# Практическая работа №2. Классификация изображений

Задача: по фотографии определить один из 29 классов достопримечательностей набора ННГУ. Программа использует метод «мешок визуальных слов» (BoW).

## Алгоритм

1. **Находим признаки.** Признак — набор чисел, который описывает небольшой участок фото. Можно выбрать один из четырёх методов:

   | `--feature` | Библиотека | Что используем |
   | --- | --- | --- |
   | `sift` | OpenCV | 128 чисел, описывающих изменения яркости около ключевой точки. |
   | `orb` | OpenCV | 256 сравнений яркости около ключевой точки. Распаковываем байты в отдельные нули и единицы. |
   | `resnet50` | PyTorch | Выход `layer4`: 7×7 участков по 2048 чисел. |
   | `efficientnet_b0` | PyTorch | Выход `features`: 7×7 участков по 1280 чисел. |

   **SIFT и ORB:** переводим фото в оттенки серого, ограничиваем длинную сторону 640 пикселями и запрашиваем до 400 ключевых точек.

   **ResNet50 и EfficientNet-B0:** переводим BGR в RGB и применяем `weights.transforms()` для весов `IMAGENET1K_V1`. Короткую сторону приводим к 256 пикселям (билинейная интерполяция для ResNet50, бикубическая для EfficientNet-B0), вырезаем центральный квадрат 224×224, делим значения пикселей на 255 и нормируем каналы. Средние RGB — `(0.485, 0.456, 0.406)`, стандартные отклонения — `(0.229, 0.224, 0.225)`. Веса не переобучаем, готовый классификатор ImageNet не используем. Каждую клетку выходной карты превращаем в отдельный дескриптор: получаем 49 описаний участков.

2. **Строим словарь.** Берём до 40 дескрипторов с каждого обучающего фото. `MiniBatchKMeans` группирует похожие дескрипторы небольшими порциями. Центр каждой группы — одно визуальное слово.
3. **Считаем гистограмму.** Каждую деталь относим к ближайшему слову. Если слову №5 соответствуют 10 из 50 деталей, в его столбце будет `10 / 50 = 0.2`. Сумма долей равна 1; если деталей нет, все столбцы нулевые.
4. **Определяем класс.** Обучаем SVM или случайный лес на гистограммах с известными классами. Перед обучением и предсказанием берём квадратный корень из долей, чтобы ослабить влияние самых частых слов.

## Запуск с нуля (Windows, PowerShell)

В чистом клоне нет окружения `.venv`, датасета и обученных файлов `.joblib`: они исключены через `.gitignore`. Выполняйте команды по порядку в одном окне PowerShell, начиная из корня репозитория.

### 1. Установить зависимости

Установите Python 3.11 с Windows Launcher (`py`), если его ещё нет:

```powershell
cd .\KondakovVS\2_ImageClassification
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $python main.py --help
```

Активировать окружение не нужно: `& $python` запускает Python из `.venv`. Видеокарта не требуется. При первом запуске ResNet50 и EfficientNet-B0 автоматически скачиваются готовые веса, поэтому нужен интернет.

### 2. Подготовить датасет

Скачайте [архив набора данных ННГУ](https://cloud.unn.ru/s/MPfwfnbB6HaSXLC) (около 6,5 ГБ) и положите `Dataset.zip` в папку работы. Распакуйте его:

```powershell
New-Item -ItemType Directory -Force .\dataset | Out-Null
tar.exe -xf .\Dataset.zip -C .\dataset
$data = '.\dataset\Dataset'
Get-ChildItem -LiteralPath $data -Name
```

`$data` должен указывать на папку, в которой лежат `trainval` и `test`. Если они распаковались сразу в `dataset`, задайте `$data = '.\dataset'`. Перекладывать фотографии внутри этих папок не нужно.

### 3. Обучить модели (`train`)

Каждая команда строит словарь BoW и обучает SVM на `trainval`, затем сохраняет модель в отдельный файл `.joblib`. Веса нейросетей при этом не меняются.

```powershell
# Классические признаки
& $python main.py train --data $data --feature sift --words 128 --model .\results\sift.joblib
& $python main.py train --data $data --feature orb --words 128 --model .\results\orb.joblib

# Нейросетевые признаки
& $python main.py train --data $data --feature resnet50 --words 256 --model .\results\resnet50.joblib
& $python main.py train --data $data --feature efficientnet_b0 --words 256 --model .\results\efficientnet_b0.joblib
```

Дождитесь сообщения «Модель сохранена» после каждой команды. По умолчанию используется SVM; `--classifier forest` выбирает случайный лес.

### 4. Распознать одно фото (`predict`)

Возьмите одну фотографию из тестовой папки и распознайте её обученной моделью EfficientNet-B0:

```powershell
$testFolder = Join-Path $data 'test'
$photo = (Get-ChildItem -LiteralPath $testFolder -Recurse -File |
    Where-Object { $_.Extension -in '.jpg', '.jpeg', '.png' } |
    Select-Object -First 1).FullName

& $python main.py predict --image "$photo" --model .\results\efficientnet_b0.joblib --output .\results\prediction.png
```

Класс выводится в терминал, а фото с гистограммой сохраняется в `results/prediction.png`. Чтобы распознать своё фото, укажите его путь вместо `"$photo"`. Флаг `--show` дополнительно открывает окно с графиком.

### 5. Проверить точность (`test`)

```powershell
& $python main.py test --data $data --model .\results\efficientnet_b0.joblib
```

Программа проверит все 2 354 фото из `test` и выведет процент и число верных ответов. Повторного обучения нет. Для проверки другого варианта замените путь в `--model`. В `test` и `predict` не нужно указывать `--feature`: программа читает его из сохранённой модели. Загружайте только доверенные файлы `.joblib`.

## Структура кода

| Файл | Назначение |
| --- | --- |
| `main.py` | `cli_argument_parser`, `run_train`, `run_test`, `run_predict`, обработка ошибок и логирование, `plot_histogram` и `visualize_image_with_histogram`. |
| `features.py` | `read_image`, фабрика `FeatureExtractor.create`, базовые классы `ClassicalExtractor` и `CnnExtractorBase` и четыре реализации `detect_and_compute`. |
| `data.py` | Интерфейс `DataLoader` и `NnsuDataLoader`: возвращают пары «путь к файлу, название класса». |
| `bow.py` | `BagOfWords`: строит словарь и гистограмму, обучает классификатор, предсказывает класс, сохраняет и загружает модель. |

## Результаты

Обучение на 1 333 снимках `trainval`, оценка на 2 354 отдельных снимках `test`. Для всех вариантов использовался SVM с `C=10`.

| Метод | Слов в словаре | Верных ответов | Точность |
| --- | ---: | ---: | ---: |
| SIFT | 128 | 909 | 38,62% |
| ORB | 128 | 478 | 20,31% |
| ResNet50 | 256 | 1 578 | 67,03% |
| EfficientNet-B0 | 256 | 1 631 | **69,29%** |