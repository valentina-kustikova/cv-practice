# Лабораторная №2. Классификация изображений

## Реализация

Программа классифицирует фотографии архитектурных сооружений по 28 классам. В `main.py` реализованы обучение (`train`), оценка на тестовой выборке (`test`), классификация одного изображения (`predict`) и извлечение тензоров (`extract`). Результат классификации можно сохранить вместе с гистограммой визуальных слов.

## Алгоритмы

- **Классические признаки.** SIFT описывает локальные градиенты в нескольких масштабах. ORB находит углы методом FAST и строит бинарные дескрипторы по яркости. AKAZE выделяет точки в нелинейном масштабном пространстве и использует дескриптор M-LDB.
- **Признаки CNN.** В `models/feature_extractors.py` реализованы EfficientNet-B0, EfficientNet-V2-S, MobileNetV2 и ResNet-18. После изменения размера и нормализации ImageNet forward hook сохраняет выход выбранного модуля. Из карты `(1, C, H, W)` формируются `H × W` дескрипторов длины `C` с L2-нормализацией. Имя модуля задаётся через `--layer`. В режиме `extract` можно получить выходы всех вызванных модулей.
- **Bag of Words.** `BagOfWords` строит словарь визуальных слов методом MiniBatchKMeans. Гистограмма показывает, сколько дескрипторов отнесено к каждому слову. Для лучшей модели используется PCA до 128 компонент, словарь из 1 500 слов, нормализация гистограммы и TF-IDF перед логистической регрессией.
- **Признаки всех свёрток.** Сохранённые модели MobileNetV2 и ResNet-18 собирают карты 52 и 20 свёрток соответственно. Карты приводятся к сетке 7 × 7, нормализуются и объединяются по каналам. Полученные дескрипторы преобразуются в гистограмму из 100 слов. Для классификации используются StandardScaler и SVM.

В режимах `test` и `predict` `BagOfWords.load_model` загружает словарь, классификатор и настройки признаков из `.pkl`. Модуль `utils/metrics.py` вычисляет accuracy как долю верных предсказаний.

## Результаты

**EfficientNet-B0 — 81,78% accuracy** на полном тесте. Верно распознано 1 899 из 2 322 изображений по 28 классам. Macro F1 — 0,8399, weighted F1 — 0,8300.

| Экстрактор | Слой | Вход | Словарь | Классификатор и обработка | Accuracy |
|---|---|---|---:|---|---:|
| EfficientNet-B0 | `features.8` | 224 × 224 | 150 | SVM + StandardScaler | 68,82% |
| EfficientNet-V2-S | `features.7` | 384 × 384 | 500 | SVM + PCA + TF-IDF | 71,62% |
| EfficientNet-B0 | `features.8` | 224 × 224 | 800 | SVM + TF-IDF | 74,68% |
| EfficientNet-B0 | `features.8` | 320 × 320 | 1 000 | SVM + PCA + TF-IDF | 74,81% |
| EfficientNet-B0 | `features.8` | 224 × 224 | 1 000 | LogisticRegression + PCA + TF-IDF | 77,05% |
| **EfficientNet-B0** | `features.8` | 320 × 320 | 1 500 | LogisticRegression + PCA + TF-IDF | **81,78%** |

В таблице приведены и прежние эксперименты. Текущий EfficientNet-B0 использует вход 320 × 320.

На `data/kreml.jpg` EfficientNet-B0 правильно определяет Нижегородский кремль. MobileNetV2 и ResNet-18 на этом примере ошибаются.

## Запуск

Выполнять в PowerShell из папки `2_ImageClassification`. При первом запуске установить зависимости.

```powershell
python -m pip install -r requirements.txt
```

### Классификация одного фото

```powershell
python main.py --mode predict --model_path models/effnet_b0_320_logreg_k1500.pkl --image_path data/kreml.jpg --vis_save saved/efficientnet.png --show
python main.py --mode predict --model_path models/mobilenet_v2_all_layers.pkl --image_path data/kreml.jpg --vis_save saved/mobilenet.png --show
python main.py --mode predict --model_path models/resnet18_all_layers.pkl --image_path data/kreml.jpg --vis_save saved/resnet.png --show
```

### Выбор слоя по имени

```powershell
python main.py --extractor efficientnet_b0 --list_layers
python main.py --mode extract --extractor efficientnet_b0 --layer features.4 --image_path data/kreml.jpg
python main.py --mode extract --extractor resnet18 --layer layer3 --image_path data/kreml.jpg
python main.py --mode extract --extractor efficientnet_b0 --layer all --image_path data/kreml.jpg
```

`features.4` даёт тензор `(1, 80, 20, 20)`. Для EfficientNet-B0 список содержит 329 модулей, вызванных при пробном проходе. `--layer all` показывает формы их выходов. Для сохранения тензоров добавить `--tensor_save saved/layers.npz`.

[Архитектурный датасет](https://cloud.unn.ru/s/MPfwfnbB6HaSXLC)

### Быстрый тест трёх моделей

В `$data` указать путь к каталогу с `trainval` и `test`. Тест выполняется на одном фото каждого класса.

```powershell
$data = "$HOME/Downloads/Dataset/Dataset"
python main.py --mode test --data_dir "$data" --model_path models/effnet_b0_320_logreg_k1500.pkl --max_per_class 1
python main.py --mode test --data_dir "$data" --model_path models/mobilenet_v2_all_layers.pkl --max_per_class 1
python main.py --mode test --data_dir "$data" --model_path models/resnet18_all_layers.pkl --max_per_class 1
```

### Полный тест EfficientNet-B0

```powershell
$data = "$HOME/Downloads/Dataset/Dataset"
python main.py --mode test --data_dir "$data" --model_path models/effnet_b0_320_logreg_k1500.pkl --cm_path saved/cm_best.png --results_csv saved/results.csv
```

### Короткое обучение и проверка

```powershell
$data = "$HOME/Downloads/Dataset/Dataset"
python main.py --mode train --data_dir "$data" --extractor efficientnet_b0 --layer features.4 --n_clusters 20 --classifier logreg --max_per_class 2 --model_path saved/demo.pkl
python main.py --mode test --data_dir "$data" --model_path saved/demo.pkl --max_per_class 2
```

<details>
<summary>Переобучение лучшей модели и запуск SIFT</summary>

```powershell
$data = "$HOME/Downloads/Dataset/Dataset"
python main.py --mode train --data_dir "$data" --extractor efficientnet_b0 --layer features.8 --n_clusters 1500 --classifier logreg --model_path saved/retrained.pkl
python main.py --mode train --data_dir "$data" --extractor sift --n_clusters 100 --classifier svm --max_per_class 20 --model_path saved/sift.pkl
```

Для других классических дескрипторов указать `orb` или `akaze` вместо `sift`.

</details>