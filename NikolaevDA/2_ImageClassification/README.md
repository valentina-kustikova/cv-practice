# Лабораторная работа №2. Классификация изображений методом Bag-of-Words

Мини-отчёт по практической работе №2: классификация изображений достопримечательностей на основе подхода «мешок визуальных слов» (Bag-of-Words, BoW) с классическими локальными дескрипторами OpenCV и признаками, извлекаемыми с произвольных слоёв предобученных CNN PyTorch.

## Постановка задачи

Требуется классифицировать изображения зданий и достопримечательностей по 29 классам. Для каждого изображения:

1. Извлечь набор локальных дескрипторов:
   - классические методы OpenCV — **SIFT** и **AKAZE**;
   - признаки со слоя CNN — **EfficientNet-B0** и **ConvNeXt-Tiny** (PyTorch/torchvision, без дообучения).
2. Построить визуальный словарь из `K` слов методом K-means на дескрипторах обучающей выборки.
3. Для каждого изображения вычислить BoW-гистограмму (частоты слов) и обучить классификатор scikit-learn.
4. Сохранить модель (словарь + классификатор + параметры экстрактора) в файл и поддержать три режима работы: `train`, `test`, `predict` (с визуализацией BoW-гистограммы для одного изображения).

## Данные

Используется набор данных `Dataset` (архив `Dataset.zip`) со следующей структурой:

```
Dataset/
├── trainval/
│   ├── NNSUDataset/<класс>/*.jpg
│   └── ExtDataset/<класс>/*.jpg
└── test/
    ├── NNSUDataset/<класс>/*.jpg
    └── ExtDataset/<класс>/*.jpg
```

| Выборка | NNSUDataset | ExtDataset | Всего изображений | Классов |
| --- | ---: | ---: | ---: | ---: |
| `trainval` (`train`) | 636 | 697 | **1333** | 29 |
| `test` (`test`) | 1376 | 978 | **2354** | 29 |

Классы — 29 достопримечательностей Нижнего Новгорода, Москвы и Санкт-Петербурга (плюс класс `00_Other`), например `01_NizhnyNovgorodKremlin`, `14_MoscowKremlin`, `13_StPetersburgHermitage`. В `trainval` на класс приходится от 17 до 112 изображений, в `test` — от 14 до 270 (классы распределены неравномерно, и часть классов из `test` встречается только в `ExtDataset` обучающей выборки).

В `samples/` лежат три отдельных изображения для демонстрации режима `predict`:
`1_chkalov_staircase.jpg`, `2_st_basils_cathedral.jpg`, `3_cathedral_mosque.jpg`.

## Архитектура и программная реализация

```
2_ImageClassification/
├── data.py                 # загрузка изображений и разметки
├── extractors.py           # классические и CNN-экстракторы дескрипторов
├── bow.py                  # BagOfWords: словарь, гистограммы, классификатор, save/load
├── visualization.py        # графики BoW-гистограмм
├── main.py                 # CLI: train / test / predict
├── run_experiments.ps1     # пакетный запуск серии экспериментов
├── summarize_results.py    # сводка по CSV-предсказаниям
├── requirements.txt
├── models/                 # сохранённые обученные модели (*.joblib)
├── results/                # CSV-предсказания и логи экспериментов
└── samples/                # примеры изображений и результаты predict
```

### `data.py`

- `read_image(path)` — читает изображение в BGR через `np.fromfile` + `cv2.imdecode`, поэтому корректно работает с путями, содержащими кириллицу (важно для Windows).
- `DataLoader` (ABC) — абстрактный загрузчик: `find_classes()`, `list_samples(split)`, `load(split)` (возвращает список путей и массив индексов классов).
- `LandmarksDataLoader` — реализация для структуры `Dataset`: `train` → `trainval`, `test` → `test`, обходит `NNSUDataset` и `ExtDataset`, поддерживает расширения `.jpg/.jpeg/.png/.bmp/.webp`. Классы упорядочены лексикографически, что гарантирует одинаковое соответствие «имя класса → индекс» при обучении и тестировании.
- `DATA_LOADERS` — реестр загрузчиков (сейчас `landmarks`).

### `extractors.py`

- `FeatureExtractor` (ABC) — общий интерфейс: `detect_and_compute(image) -> np.ndarray (N × D, float32)`, `get_params()` и статическая фабрика `FeatureExtractor.create(name, **params)`.
- `ClassicalExtractor(image_size=640, nfeatures=1000)` — общая часть классических методов: изображение уменьшается пропорционально, если большая сторона больше `image_size` (`cv2.INTER_AREA`), переводится в оттенки серого, затем вызывается `detectAndCompute`.
- `SiftExtractor` (`sift`) — `cv2.SIFT_create(nfeatures=1000)`, дескрипторы 128-D. Постобработка — **RootSIFT**: L1-нормировка строк и поэлементный квадратный корень.
- `AkazeExtractor` (`akaze`) — `cv2.AKAZE_create(threshold=0.001)`. Если детектор нашёл больше `nfeatures` точек, остаются `nfeatures` с наибольшим откликом. Бинарный дескриптор MLDB (61 байт = 488 бит) распаковывается через `np.unpackbits` в вещественный вектор из 0/1, поэтому квадрат евклидова расстояния в K-means совпадает с расстоянием Хэмминга.
- `CnnExtractorBase(layer, input_size=288)` — общая часть CNN-экстракторов:
  - в **конструкторе** создаётся обрезанная модель через `torchvision.models.feature_extraction.create_feature_extractor(base_model, return_nodes=[layer])` (выбор произвольного слоя задаётся параметром `--layer`);
  - предобработка входа (`preprocess`): масштабирование с сохранением пропорций так, чтобы меньшая сторона стала равна `input_size` (`INTER_AREA` при уменьшении, `INTER_CUBIC` при увеличении), BGR → RGB, нормировка `/255` и стандартизация по статистикам ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), перестановка `HWC → CHW`, добавление batch-размерности;
  - прямой проход без градиентов (`torch.no_grad()`) до выбранного слоя;
  - постобработка выхода (`detect_and_compute`): карта признаков `C × H × W` преобразуется в матрицу локальных дескрипторов `(H·W) × C` (каждая пространственная позиция — отдельный дескриптор), после чего каждая строка L2-нормируется; например, для входа 288×288 `features.8` EfficientNet-B0 даёт карту `1280 × 9 × 9` → 81 дескриптор размерности 1280, `features.7` ConvNeXt-Tiny — `768 × 9 × 9` → 81 дескриптор, `features.5` — `384 × 18 × 18` → 324 дескриптора;
  - для одномерного выхода (например, после global pooling) формируется один дескриптор `1 × C`.
- `EfficientNetB0Extractor` (`efficientnet_b0`) — веса `EfficientNet_B0_Weights.IMAGENET1K_V1`, слой по умолчанию `features.8` (1280 каналов).
- `ConvNeXtTinyExtractor` (`convnext_tiny`) — веса `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`, слой по умолчанию `features.7` (768 каналов).
- `EXTRACTORS` — реестр экстракторов для фабрики.

### `bow.py`

- `BagOfWords(extractor, vocab_size=1000, classifier='linear_svm', pca_dim=None, use_tfidf=False, seed=42)`:
  - `build_vocabulary(descriptors)` — при заданном `pca_dim` (меньше размерности дескриптора) выполняется снижение размерности через `cv2.PCACompute2`/`cv2.PCAProject`; затем словарь строится `cv2.kmeans` с инициализацией `KMEANS_PP_CENTERS`, `attempts=3`, максимум 100 итераций, `eps=1e-4`;
  - `quantize(descriptors)` — сопоставление каждому дескриптору ближайшего слова словаря через матричное разложение `||x − c||² = ||x||² − 2x·cᵀ + ||c||²` (без хранения матрицы попарных расстояний);
  - `compute_histogram(descriptors)` — подсчёт слов и L1-нормировка гистограммы (при пустом наборе дескрипторов — нулевая гистограмма);
  - `train(histograms, labels, class_names)` — опциональное TF-IDF взвешивание и обучение классификатора;
  - `predict_histograms(histograms)` — предсказание по матрице гистограмм;
  - `predict(image)` — классификация одного изображения, возвращает имя класса и BoW-гистограмму;
  - `save_model(path)` / `load_model(path)` — сериализация через `joblib`: сохраняются имя и параметры экстрактора, словарь, PCA-компоненты, IDF-веса, классификатор и имена классов; при загрузке экстрактор воссоздаётся фабрикой `FeatureExtractor.create`.
- `build_classifier(name, seed)` и `CLASSIFIERS`:
  - `linear_svm` — `sqrt` (Hellinger) → `StandardScaler` → `LinearSVC(C=0.01, max_iter=5000)`;
  - `logreg` — `sqrt` → `StandardScaler` → `LogisticRegression(C=0.1, max_iter=3000)` (для scikit-learn ≥ 1.10 используется эквивалентный параметр `alpha=10.0`);
  - `svm` — RBF-`SVC(C=10, gamma='scale')`; `rf` — `RandomForestClassifier(n_estimators=500)`; `knn` — `KNeighborsClassifier(n_neighbors=7, weights='distance')`.
  Квадрирование L1-гистограмм (преобразование Хеллингера) выравнивает вклад часто встречающихся и редких слов перед масштабированием и линейным классификатором.

### `visualization.py`

- `plot_histogram(histogram, title, save_path, show)` — отдельный график BoW-гистограммы.
- `visualize_image_with_histogram(image, histogram, predicted_label, save_path, show)` — совместный рисунок «изображение + предсказанный класс + BoW-гистограмма»; топ-5 самых частых слов подсвечиваются цветом и подписываются в легенде, в заголовке гистограммы выводится число активных слов.

### `main.py`

CLI на `argparse` с подкомандами `train`, `test`, `predict` и логированием этапов:

- `train` — этап 1/3: сбор дескрипторов со случайных `--vocab-images` (500) обучающих изображений и построение словаря; этап 2/3: вычисление BoW-гистограмм всех обучающих изображений; этап 3/3: обучение классификатора, вывод точности на обучающей выборке и сохранение модели.
- `test` — загрузка модели, вычисление гистограмм тестовой выборки, вывод accuracy, `classification_report` и матрицы ошибок; опционально сохранение CSV (`path,true,predicted`).
- `predict` — загрузка модели, классификация одного изображения, вывод предсказанного класса и сохранение графиков (гистограмма и совместный рисунок) в `--save-dir`.

Основные аргументы `train`:

| Аргумент | По умолчанию | Назначение |
| --- | --- | --- |
| `-d, --data` | — | корневая директория датасета (обязателен) |
| `-e, --extractor` | — | `sift`, `akaze`, `efficientnet_b0`, `convnext_tiny` |
| `-m, --model` | — | путь сохранения/загрузки модели `.joblib` |
| `-k, --vocab-size` | `1000` | размер словаря K |
| `-c, --classifier` | `linear_svm` | `linear_svm`, `logreg`, `svm`, `rf`, `knn` |
| `--vocab-images` | `500` | число изображений для построения словаря |
| `--max-descriptors` | `200000` | лимит дескрипторов для K-means (равномерно на изображение) |
| `--pca` | авто (`128` для CNN, `0` для классических) | размерность PCA перед K-means (`0` — выключить) |
| `--tfidf` | выкл. | TF-IDF взвешивание гистограмм |
| `--image-size` | `640` | SIFT/AKAZE: максимальная длина большей стороны |
| `--nfeatures` | `1000` | SIFT/AKAZE: максимум ключевых точек |
| `--akaze-threshold` | `0.001` | AKAZE: порог отклика детектора |
| `--layer` | слой по умолчанию модели | CNN: имя слоя для `create_feature_extractor` |
| `--input-size` | `288` | CNN: размер меньшей стороны входного изображения |
| `--seed` | `42` | зерно генератора |

## Запуск

Создание окружения (Python 3.12, CPU-версия PyTorch):

```powershell
cd NikolaevDA\2_ImageClassification
uv venv --python 3.12 .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Обучение и тестирование на полном датасете:

```powershell
# классический экстрактор: SIFT + логистическая регрессия, K=1000
.\.venv\Scripts\python.exe main.py train -d Dataset -e sift -c logreg -k 1000 -m models\sift.joblib
.\.venv\Scripts\python.exe main.py test  -d Dataset -m models\sift.joblib -o results\sift.csv

# CNN: EfficientNet-B0 (слой features.8, PCA до 128), K=2000
.\.venv\Scripts\python.exe main.py train -d Dataset -e efficientnet_b0 -c linear_svm -k 2000 -m models\efficientnet_b0_k2000.joblib
.\.venv\Scripts\python.exe main.py test  -d Dataset -m models\efficientnet_b0_k2000.joblib -o results\efficientnet_b0_k2000.csv

# CNN с произвольным слоем: ConvNeXt-Tiny, слой features.5
.\.venv\Scripts\python.exe main.py train -d Dataset -e convnext_tiny --layer features.5 -c linear_svm -k 1000 -m models\convnext_tiny_f5.joblib
.\.venv\Scripts\python.exe main.py test  -d Dataset -m models\convnext_tiny_f5.joblib -o results\convnext_tiny_f5.csv
```

Пакетный запуск серии экспериментов и сводка результатов:

```powershell
# формат аргумента: <extractor>:<classifier>[:<K>]
powershell -ExecutionPolicy Bypass -File run_experiments.ps1 sift:logreg efficientnet_b0:linear_svm:2000
.\.venv\Scripts\python.exe summarize_results.py results\efficientnet_b0_k2000.csv
```

Классификация одного изображения с визуализацией:

```powershell
.\.venv\Scripts\python.exe main.py predict -m models\convnext_tiny_f5.joblib `
    -i samples\1_chkalov_staircase.jpg -s samples\predict --no-show
```

## Результаты

Обучение: 1333 изображения `trainval`; построение словаря по 500 случайным изображениям; тестирование: 2354 изображения `test`. Для классических экстракторов PCA не применялся, для CNN — PCA до 128 компонент перед K-means. Все CNN использовались как фиксированные извлекатели признаков (без fine-tuning).

### Сводная таблица (полная тестовая выборка)

| Модель | Экстрактор / слой | K | Классификатор | Accuracy | NNSUDataset | ExtDataset | Macro recall |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `sift` | SIFT (RootSIFT) | 1000 | `logreg` | 0.6185 | 0.6025 | 0.6411 | 0.6349 |
| `sift_k2000` | SIFT (RootSIFT) | 2000 | `logreg` | 0.6385 | 0.6286 | 0.6524 | 0.6479 |
| `akaze` | AKAZE (MLDB) | 1000 | `logreg` | 0.4274 | 0.4295 | 0.4243 | 0.4225 |
| `efficientnet_b0` | EfficientNet-B0, `features.8` | 1000 | `linear_svm` | 0.8432 | 0.7980 | 0.9070 | 0.8778 |
| `efficientnet_b0_k2000` | EfficientNet-B0, `features.8` | 2000 | `linear_svm` | 0.8539 | 0.8103 | 0.9151 | 0.8877 |
| `convnext_tiny` | ConvNeXt-Tiny, `features.7` | 1000 | `linear_svm` | 0.8118 | 0.7747 | 0.8640 | 0.8302 |
| `convnext_tiny_f5` | ConvNeXt-Tiny, `features.5` | 1000 | `linear_svm` | **0.8789** | 0.8488 | 0.9213 | 0.8973 |

CSV с предсказаниями всех моделей и логи обучения лежат в `results/`, обученные модели — в `models/`.

### Анализ ошибок (лучшая модель — ConvNeXt-Tiny, `features.5`, K=1000)

Лучшая модель правильно классифицирует 2069 из 2354 изображений (285 ошибок). Основные пары перепутывания:

| Истинный класс | Предсказанный класс | Ошибок |
| --- | --- | ---: |
| `01_NizhnyNovgorodKremlin` | `14_MoscowKremlin` | 26 |
| `15_NNStateAcademicDramaTheaterGorky` | `03_RukavishnikovEstate` | 21 |
| `12_NizhnyNovgorodFair` | `00_Other` | 12 |
| `04_ArkhangelskCathedral` | `14_MoscowKremlin` | 11 |
| `16_ChurchOfTheNativityWithTheRoyalChapel` | `10_AlexanderNevskyCathedral` | 9 |
| `01_NizhnyNovgorodKremlin` | `02_ChkalovStaircase` | 7 |
| `12_NizhnyNovgorodFair` | `08_PalaceOfLabor` | 7 |
| `15_NNStateAcademicDramaTheaterGorky` | `08_PalaceOfLabor` | 7 |

Классы с наименьшей полнотой (recall): `15_NNStateAcademicDramaTheaterGorky` — 0.573, `16_ChurchOfTheNativityWithTheRoyalChapel` — 0.693, `12_NizhnyNovgorodFair` — 0.788, `04_ArkhangelskCathedral` — 0.788, `23_Nizhpolograf` — 0.824. При этом у театра Горького precision = 1.000 — его изображения почти всегда уходят в другие классы (чаще в `03_RukavishnikovEstate`), а у `14_MoscowKremlin` наоборот: recall = 0.895, но precision = 0.481 — модель часто «притягивает» к Московскому Кремлю похожие постройки (26 ошибок из `01_NizhnyNovgorodKremlin`, 11 из `04_ArkhangelskCathedral`).

Наблюдения:

- **Домен и дисбаланс.** На `ExtDataset` (978 изображений) лучшая модель даёт 0.921, на `NNSUDataset` (1376) — 0.849. В `trainval/NNSUDataset` присутствуют только 13 классов из 29, поэтому большинство классов модель видит только по фотографиям `ExtDataset`, а тест `NNSUDataset` содержит 20 классов; кроме того, распределение классов в тесте сильно неравномерно (от 14 до 270 изображений).
- **Похожие архитектурные стили.** Основные ошибки — между однотипными постройками и соборами с близким силуэтом: нижегородский и московский Кремль, театр Горького и усадьба Рукавишникова, Архангельский собор и Московский Кремль, ярмарка и «прочее». Локальные BoW-признаки без учёта пространственного расположения слов плохо различают такие пары.
- **Классические дескрипторы vs CNN.** SIFT (0.619) заметно лучше AKAZE (0.427) за счёт более информативного 128-мерного градиентного дескриптора и RootSIFT-нормировки; AKAZE с бинарным MLDB и порогом 0.001 чаще ошибается на размытых и повторяющихся фасадах. Все CNN (0.812–0.879) существенно превосходят классические методы, так как извлекают семантически более устойчивые признаки с плотной карты `features`.
- **Размер словаря.** Увеличение `K` с 1000 до 2000 повысило точность и для EfficientNet-B0 (с 0.843 до 0.854, +1.1 п.п.), и для SIFT (с 0.619 до 0.639, +2.0 п.п.), но привело к росту времени обучения/инференса и размера модели (для SIFT — почти вдвое).
- **Слой CNN.** Для ConvNeXt-Tiny слой `features.7` (768 каналов, stride 32, 81 дескриптор на изображение) даёт 0.812; переход на слой `features.5` (384 канала, stride 16, 324 дескриптора — в 4 раза больше локальных дескрипторов на изображение, PCA 384 → 128) повышает точность до **0.879** (+6.7 п.п.) — это лучший результат среди всех моделей. Плата за более детальную карту признаков — время: обучение на CPU заняло ~22.5 мин, тестирование ~11.8 мин против ~25 мин суммарно у `features.7`.
- **Комплементарность методов.** Объединение ответов всех семи моделей («хотя бы одна права») покрывает 95.5% тестовой выборки, только четырёх CNN — 93.9%, что говорит о разной природе ошибок моделей и о потенциале ансамблирования.

## Пример работы `predict`

Для лучшей модели `convnext_tiny_f5.joblib`:

| Изображение | Предсказанный класс |
| --- | --- |
| `samples/1_chkalov_staircase.jpg` | `02_ChkalovStaircase` |
| `samples/2_st_basils_cathedral.jpg` | `17_MoscowStBasilsCathedral` |
| `samples/3_cathedral_mosque.jpg` | `09_NizhnyNovgorodCathedralMosque` |

![Чкаловская лестница: предсказание и BoW-гистограмма](samples/predict/1_chkalov_staircase_with_histogram.png)

![Собор Василия Блаженного: предсказание и BoW-гистограмма](samples/predict/2_st_basils_cathedral_with_histogram.png)

![Нижегородская соборная мечеть: предсказание и BoW-гистограмма](samples/predict/3_cathedral_mosque_with_histogram.png)

На совместных графиках слева показано исходное изображение с предсказанным классом, справа — L1-нормированная BoW-гистограмма (по горизонтали — индексы визуальных слов, по вертикали — их доля); топ-5 наиболее частых слов выделены цветом.

## Вывод

Реализовано приложение для классификации изображений методом Bag-of-Words: абстрактные классы загрузки данных и извлечения признаков с фабриками, два классических экстрактора OpenCV (SIFT/RootSIFT, AKAZE), два CNN-экстрактора PyTorch с выбором произвольного слоя через `create_feature_extractor` и корректным преобразованием карты признаков в локальные дескрипторы, BoW с PCA, K-means, Hellinger-преобразованием и набором классификаторов, режимы `train`/`test`/`predict` и визуализация гистограмм. Лучший результат на полной тестовой выборке — **0.8789 accuracy** (ConvNeXt-Tiny, слой `features.5`, K=1000, `linear_svm`; 0.8488 на `NNSUDataset` и 0.9213 на `ExtDataset`).
