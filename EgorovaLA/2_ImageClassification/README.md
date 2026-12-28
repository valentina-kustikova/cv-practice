# Практическая работа №2. Классификация изображений методом Bag of Visual Words

Приложение распознаёт архитектурные сооружения по гистограмме визуальных слов. На 2 322 тестовых изображениях из 28 классов готовая модель EfficientNet-B0 + BoW + LogisticRegression дала **81,78%** правильных ответов (1 899 из 2 322).

## Быстрый запуск

Выполняйте команды из `EgorovaLA/2_ImageClassification` в отдельном виртуальном окружении. Для примеров с `data/kreml.jpg` достаточно файлов из этой ветки.

```bash
python -m pip install -r requirements.txt
python main.py --mode predict --model_path saved/effnet_b0_320_logreg_k1500.pkl --image_path data/kreml.jpg --hist_save saved/hist.png --vis_save saved/vis.png
```

Ожидаемый класс — `01_NizhnyNovgorodKremlin`. С флагом `--show` откроются графики. Для AKAZE закреплена версия OpenCV 4.14.0.94, а для загрузки сохранённого классификатора — scikit-learn 1.9.1.

## Готовые классификаторы MobileNetV2 и ResNet-18

В режиме `predict` достаточно указать файл модели и изображение. Для показа гистограммы и фотографии в окне добавьте `--show`.

```bash
python main.py --mode predict --model_path models/mobilenet_v2_all_layers.pkl --image_path data/kreml.jpg --vis_save saved/mobilenet.png
python main.py --mode predict --model_path models/resnet18_all_layers.pkl --image_path data/kreml.jpg --vis_save saved/resnet.png
```

Для проверки на [датасете](https://cloud.unn.ru/s/MPfwfnbB6HaSXLC) замените `/path/to/Dataset` путём к каталогу, содержащему папку `test`. Для полного теста уберите `--max_per_class 1`.

```bash
python main.py --mode test --data_dir "/path/to/Dataset" --model_path models/mobilenet_v2_all_layers.pkl --max_per_class 1
python main.py --mode test --data_dir "/path/to/Dataset" --model_path models/resnet18_all_layers.pkl --max_per_class 1
```

В `test` и `predict` функция `BagOfWords.load_model` читает из файла `.pkl` название сети и параметры извлечения признаков. Параметры `--extractor` и `--layer` для этих команд не нужны. У двух моделей с суффиксом `_all_layers` сохранена схема `all_conv_pool_l2_v1`. При загрузке проверяются порядок свёрток, размерность, сетка и контрольная сумма весов CNN.

| Модель | Число слоёв Conv2d | Матрица дескрипторов для одного фото |
|---|---:|---:|
| MobileNetV2 | 52 | 49 × 17 056 |
| ResNet-18 | 20 | 49 × 4 800 |

1. Вход размером 224 × 224 проходит через сеть. Хуки получают выходы всех свёрток.
2. Для каждого слоя `adaptive_avg_pool2d` приводит карту к сетке 7 × 7. В каждой ячейке вектор каналов этого слоя проходит L2-нормализацию.
3. Векторы одинаковых позиций объединяются по каналам в порядке, сохранённом при обучении. Получается 49 дескрипторов на фото.
4. K-Means сопоставляет каждый дескриптор одному из 100 визуальных слов. Их частоты проходят L2-нормализацию без извлечения квадратного корня. Сохранённый `StandardScaler` масштабирует гистограмму, а SVM выбирает класс.

Правильность загрузки и точность классификации — разные проверки. На `data/kreml.jpg` обе эти модели ошибаются и воспроизводят ответы исходной версии. Для демонстрации правильного распознавания Кремля используйте EfficientNet-B0 из раздела «Быстрый запуск».

## Выбор слоя без обучения

```bash
python main.py --extractor efficientnet_b0 --list_layers
python main.py --mode extract --extractor efficientnet_b0 --layer features.4 --image_path data/kreml.jpg --tensor_save saved/layer4.npz
python main.py --mode extract --extractor resnet18 --layer layer3 --image_path data/kreml.jpg
python main.py --mode extract --extractor efficientnet_b0 --layer all --image_path data/kreml.jpg --tensor_save saved/all.npz
```

В `extract` выводятся названия модулей и формы исходных тензоров. Флаг `--tensor_save` сохраняет их в архив NumPy. Например, `np.load("saved/layer4.npz")["features.4"]` вернёт тензор формы `(1, 80, 20, 20)`. Для BoW эта карта превращается в 400 дескрипторов длины 80.

`--list_layers` показывает модули, вызванные при пробном проходе. В проверенной версии EfficientNet-B0 их 329 из 336 зарегистрированных. В семи блоках без остаточного соединения пропускается `stochastic_depth`. При `--layer all` временные хуки собирают выходы всех вызванных модулей за один проход по изображению. Повторные вызовы одного модуля получают суффиксы `#2`, `#3` и т. д. Для EfficientNet-B0 архив занимает около 249 МБ. Чтобы только увидеть размеры, опустите `--tensor_save`.

## Модели и данные

В `models/` находятся веса ImageNet из torchvision для всех четырёх сетей. Локальные файлы загружаются через `torch.load` и `load_state_dict`. Для запуска другой CNN достаточно сменить `--extractor` в `extract` или `train`.

| Экстрактор | Локальные веса | Источник |
|---|---|---|
| efficientnet_b0 | `models/efficientnet_b0.pth` | [torchvision](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth) |
| efficientnet_v2_s | `models/efficientnet_v2_s.pth` | [torchvision](https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth) |
| resnet18 | `models/resnet18.pth` | [torchvision](https://download.pytorch.org/models/resnet18-f37072fd.pth) |
| mobilenet_v2 | `models/mobilenet_v2.pth` | [torchvision](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth) |

Файл `saved/effnet_b0_320_logreg_k1500.pkl` содержит параметры экстрактора, PCA, словарь, TF-IDF, классификатор и имена классов. В режимах `test` и `predict` используется слой из этого файла. Для классификации с другим слоем сначала обучите отдельную модель. При выборе одного модуля, вызываемого несколько раз, используется его последний выход.

Для обучения и теста распакуйте [датасет](https://cloud.unn.ru/s/MPfwfnbB6HaSXLC). Вместо `/path/to/Dataset` укажите каталог с папками `trainval` и `test`. В каждом разделе используются подкаталоги `NNSUDataset` и `ExtDataset`. По умолчанию класс `00_Other` исключён.

```bash
# Полный тест сохранённой модели
python main.py --mode test --data_dir "/path/to/Dataset" --model_path saved/effnet_b0_320_logreg_k1500.pkl --cm_path saved/cm.png --results_csv saved/test.csv

# Параметры лучшей модели. Новый результат сохраняется отдельно
python main.py --mode train --data_dir "/path/to/Dataset" --extractor efficientnet_b0 --layer features.8 --n_clusters 1500 --classifier logreg --model_path saved/retrained.pkl

# Короткое обучение и проверка механизма на промежуточном слое
python main.py --mode train --data_dir "/path/to/Dataset" --extractor efficientnet_b0 --layer features.4 --n_clusters 20 --classifier logreg --max_per_class 2 --model_path saved/demo.pkl
python main.py --mode test --data_dir "/path/to/Dataset" --model_path saved/demo.pkl --max_per_class 2

# Классические признаки. Вместо sift можно указать orb или akaze
python main.py --mode train --data_dir "/path/to/Dataset" --extractor sift --n_clusters 100 --classifier svm --max_per_class 20 --model_path saved/sift.pkl
```

## Архитектура и схемы работы

### Схема выполнения от `main.py`
```text
main() → cli_argument_parser()
 ├── --list_layers ──► FeatureExtractor.create() ──► вывод всех доступных имён слоёв CNN
 ├── --mode extract ─► run_extract() → extract_tensors() → формы и файл .npz по запросу
 ├── --mode train  ──► run_train()
 │                      ├── ArchitectureDataLoader.load("trainval")
 │                      ├── BagOfWords.fit()
 │                      └── BagOfWords.save_model(.pkl)
 ├── --mode test   ──► run_test()
 │                      ├── BagOfWords.load_model(.pkl)
 │                      ├── ArchitectureDataLoader.load("test")
 │                      ├── BagOfWords.predict_batch()
 │                      └── compute_and_show_metrics() (+ CSV / Confusion Matrix)
 └── --mode predict ─► run_predict()
                        ├── BagOfWords.load_model(.pkl)
                        ├── read_image() ──► BagOfWords.predict()
                        └── plot_histogram() / visualize_image_with_histogram()
```

### Схема Bag of Visual Words для обучения с одним слоем или классическими признаками
```text
[Изображения]
      │
      ▼
FeatureExtractor (SIFT / ORB / AKAZE или CNN + forward hook)
      │  матрица локальных дескрипторов (N x D)
      ▼
PCA (при D > 128 сжимаем до 128 компонент или числа примеров, если их меньше)
      │
      ▼
MiniBatchKMeans (K кластеров) ──► Словарь визуальных слов (K центроидов)
      │
      ▼
Квантование дескрипторов ──► Гистограмма частот (длина K)
      │
      ▼
Степенная нормализация (sqrt) + L2-нормализация ──► TF-IDF (L2)
      │
      ▼
Классификатор (LogisticRegression / SVM / RandomForest)
      │
      ▼
[Предсказанный класс]
```

### Получение признаков с произвольного слоя и их преобразование
Для извлечения тензора с любого слоя сети по его строковому имени (аргумент `--layer`) в `CnnExtractorBase` используется словарь модулей `dict(model.named_modules())` и хук PyTorch `register_forward_hook`. Хук сохраняет копию через `output.detach().clone()`, поэтому последующие операции на месте не меняют выход выбранного слоя.

```text
Входное BGR-изображение
   ──► Препроцессинг: BGR->RGB, Resize(input_size x input_size), ToTensor [0..1],
                      Normalize(ImageNet mean/std), unsqueeze(0)
   ──► Прямой проход model(tensor)
   ──► Forward Hook на слое modules[layer_name] перехватывает тензор (1, C, H, W)
   ──► Постпроцессинг выхода:
         squeeze(0)           -> (C, H, W)
         permute(1, 2, 0)     -> (H, W, C)
         reshape(H * W, C)    -> матрица из H*W локальных дескрипторов длины C
         L2-нормализация строк -> готовые дескрипторы (N, C) для PCA и K-Means
```

---

## Использованные алгоритмы

### Классические дескрипторы (OpenCV)
- **SIFT** (`cv2.SIFT_create`): инвариантен к масштабу и повороту, размерность дескриптора — 128.
- **ORB** (`cv2.ORB_create`): быстрый бинарный дескриптор, размерность — 32.
- **AKAZE** (`cv2.AKAZE_create`): дескриптор в нелинейном масштабном пространстве, размерность — 61.

### Нейросетевые модели (PyTorch / torchvision)
Единый конвейер пре- и постпроцессинга реализован в базовом классе `CnnExtractorBase`:
- **Препроцессинг:** конвертация BGR → RGB, масштабирование до `input_size × input_size`, преобразование в тензор `[0, 1]`, поканальная нормализация со статистиками ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), добавление оси батча `(1, 3, H, W)`.
- **Постпроцессинг выхода:** перехват тензора `(1, C, H, W)` с целевого слоя через `register_forward_hook`, разворачивание пространственных ячеек карты признаков в набор локальных дескрипторов `(H*W, C)` и их построчная L2-нормализация. Для выхода `avgpool` с пространственным размером 1 × 1 выход приводится к форме `(1, C)`.
- **Поддерживаемые модели:**
  - **EfficientNet-B0** (`input_size=320`, слой по умолчанию `features.8`, выход `(1, 1280, 10, 10)` → 100 дескрипторов размерности 1280).
  - **EfficientNet-V2-S** (`input_size=384`, слой по умолчанию `features.7`, выход `(1, 1280, 12, 12)` → 144 дескриптора размерности 1280).
  - **ResNet-18** (`input_size=224`, слой по умолчанию `layer4`, выход `(1, 512, 7, 7)` → 49 дескрипторов размерности 512).
  - **MobileNetV2** (`input_size=224`, слой по умолчанию `features.18`, выход `(1, 1280, 7, 7)` → 49 дескрипторов размерности 1280).

---

## Программная реализация
- `main.py` — парсер аргументов `cli_argument_parser`, пайплайны `run_train`, `run_test`, `run_predict`, `run_extract`, вывод списка слоёв `--list_layers`, логирование (`logging`).
- `models/feature_extractors.py` — абстрактный класс `FeatureExtractor` с фабричным методом `create()`, базовые классы `ClassicalExtractor` и `CnnExtractorBase`, наследники `SIFTExtractor`, `ORBExtractor`, `AKAZEExtractor`, `EfficientNetB0Extractor`, `EfficientNetV2SExtractor`, `ResNet18Extractor`, `MobileNetV2Extractor`.
- `models/bow_model.py` — класс `BagOfWords` (`PCA`, `MiniBatchKMeans`, `TfidfTransformer`, `compute_histogram`, `fit`, `predict`, `predict_batch`, `save_model`, `load_model`).
- `utils/dataset_loader.py` — абстрактный интерфейс `DataLoader` и его наследник `ArchitectureDataLoader` для датасета архитектурных сооружений (`NNSUDataset` + `ExtDataset`).
- `utils/image_utils.py` — `read_image` (поддержка Unicode-путей), `plot_histogram`, `visualize_image_with_histogram`.
- `utils/metrics.py` — `compute_and_show_metrics` (accuracy, `classification_report`, сохранение матрицы рассогласования).

---

## Результаты экспериментов

В `utils/metrics.py` функция `compute_and_show_metrics` вычисляет долю совпадений истинной и предсказанной меток. В таблице приведены результаты экспериментов на полном тестовом наборе. В текущем коде размер входа EfficientNet-B0 фиксирован на 320 × 320.

| Экстрактор | Слой (`--layer`) | Размер входа | Словарь (`K`) | Классификатор | Доп. обработка | Accuracy |
|------------|------------------|--------------|---------------|---------------|----------------|----------|
| EfficientNet-B0 | `features.8` | 224×224 | 150 | SVM (RBF) | StandardScaler | 68.82% |
| EfficientNet-V2-S | `features.7` | 384×384 | 500 | SVM (RBF) | PCA(128) + TF-IDF | 71.62% |
| EfficientNet-B0 | `features.8` | 224×224 | 800 | SVM (RBF) | TF-IDF | 74.68% |
| EfficientNet-B0 | `features.8` | 320×320 | 1000 | SVM (RBF) | PCA(128) + TF-IDF | 74.81% |
| EfficientNet-B0 | `features.8` | 224×224 | 1000 | LogisticRegression | PCA(128) + TF-IDF | 77.05% |
| **EfficientNet-B0** | **`features.8`** | **320×320** | **1500** | **LogisticRegression** | **PCA(128) + TF-IDF** | **81.78%** |

**Вывод:** наибольшее качество (**81.78%**, macro F1 = **0.8399**, weighted F1 = **0.8300**) достигнуто при использовании `EfficientNet-B0` (слой `features.8`, вход `320×320`), сжатия дескрипторов через `PCA(128)`, словаря из `1500` визуальных слов, взвешивания `TF-IDF` и линейного классификатора `LogisticRegression`.

