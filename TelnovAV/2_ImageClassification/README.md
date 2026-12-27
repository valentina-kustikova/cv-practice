# Практическая работа №2. Классификация изображений OpenCV и PyTorch

## 1. Цель и постановка задачи

Классификация фотографий архитектурных достопримечательностей с помощью метода Bag of Visual Words (BoW). На локальных дескрипторах тренировочных изображений строится словарь K-средних; фотографии представляются нормализованными гистограммами визуальных слов, на которых обучается ML-классификатор.

Реализованы два классических метода OpenCV (SIFT, ORB) и две предобученные CNN (ResNet-50, EfficientNet-B0) средствами PyTorch/torchvision. Доступны Linear SVM, SVM с RBF, логистическая регрессия, Random Forest и k-NN. Все три режима train, test, predict поддерживаются.

## 2. Файловая система

```text
2_ImageClassification/
├── Dataset/                   
│   ├── README.docx
│   ├── trainval/
│   │   ├── NNSUDataset/       # 00_other и 01–12
│   │   └── ExtDataset/        # классы из интернета + CSV
│   └── test/
│       ├── NNSUDataset/       # 00_other и 01–21
│       └── ExtDataset/        # классы из интернета + CSV
├── data/                      # отдельные фото для predict
│   ├── 1.jpg                 # Чкаловская лестница
│   ├── 2.jpg                 # МГУ
│   ├── 3.jpg                 # храм Василия Блаженного
│   └── other.webp            # пример 00_Other
├── main.py
├── data.py
├── extractors.py
├── bow.py
├── visualization.py
├── requirements.txt
├── requirements-cpu.txt
├── README.md
├── DEFENSE.md
└── VALIDATION.md
```

Программа берёт класс по числовому префиксу папки. Поэтому 00_Other и 00_other — один класс. Одинаковые префиксы из NNSUDataset и ExtDataset объединяются. CSV со ссылками не используется для классификации. Допустимые реальные классы — 00 (прочие объекты) и 01–28 (достопримечательности). Каталог data содержит только отдельные демонстрационные изображения; он не участвует в train/test.

## 3. Установка и запуск в VS Code (Windows)

1. Установите Python 3.11 или 3.12 (64-bit).
2. Распакуйте проект, вставьте Dataset согласно дереву выше.
3. В VS Code выберите File → Open Folder, откройте 2_ImageClassification.
4. Откройте терминал PowerShell (Ctrl + `).
5. Один раз создайте виртуальное окружение и установите библиотеки:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

Если установлен Python 3.11, вместо py -3.12 используйте py -3.11. Интернет нужен для установки и первой загрузки ImageNet-весов.

### Шаг 1. Обучить EfficientNet-B0 + Linear SVM

```powershell
.\.venv\Scripts\python.exe main.py train -d Dataset -e efficientnet_b0 -c linear_svm -m models/efficientnet_b0.joblib
```

В терминале последовательно появятся три этапа: признаки для словаря → гистограммы trainval → обучение классификатора. В результате будет создан models/efficientnet_b0.joblib.

### Шаг 2. Протестировать

```powershell
.\.venv\Scripts\python.exe main.py test -d Dataset -m models/efficientnet_b0.joblib -o results/efficientnet_b0.csv
```

В терминале Accuracy, precision, recall, F1 и матрица ошибок. В results — CSV всех прогнозов и TXT с отчётом. Реальная точность определяется после этого запуска.

### Шаг 3. Распознать отдельное фото

```powershell
.\.venv\Scripts\python.exe main.py predict -m models/efficientnet_b0.joblib -i data/1.jpg -s results
```

Будет показано окно: фотография слева, BoW-гистограмма справа. Сохраняются 1_histogram.png и 1_with_histogram.png. Можно поменять путь -i на data/2.jpg, data/3.jpg, data/other.webp или любой свой файл. Чтобы только сохранить картинки и не открывать окно, добавить --no-show.

### Остальные методы — аналогично

После активации окружения можно выполнять команды как обычно:

```powershell
python main.py train -d Dataset -e sift -c logreg -m models/sift.joblib
python main.py test -d Dataset -m models/sift.joblib -o results/sift.csv

python main.py train -d Dataset -e orb -c logreg -m models/orb.joblib
python main.py test -d Dataset -m models/orb.joblib -o results/orb.csv

python main.py train -d Dataset -e resnet50 -c linear_svm -m models/resnet50.joblib
python main.py test -d Dataset -m models/resnet50.joblib -o results/resnet50.csv
```

Если не активировали .venv, замените python на .\.venv\Scripts\python.exe.

Быстрый пробный запуск (меньший словарь и меньше изображений для его обучения, но классификатор по-прежнему использует весь trainval):

```powershell
python main.py train -d Dataset -e sift -k 32 --vocab-images 20 --max-descriptors 3000 --nfeatures 250 -m models/quick.joblib
python main.py test -d Dataset -m models/quick.joblib -o results/quick.csv
```

### Параметры

| Флаг | Назначение | По умолчанию |
|---|---|---|
| -d, --data | Корень датасета | Dataset |
| -m, --model | Путь файла модели | models/<экстрактор>.joblib при train; models/efficientnet_b0.joblib при test/predict |
| -e, --extractor | sift, orb, resnet50, efficientnet_b0 | efficientnet_b0 |
| -c, --classifier | linear_svm, svm, logreg, rf, knn | linear_svm |
| -k, --vocab-size | Число слов | 1000 |
| --vocab-images | Случайное число фото для словаря | 500 |
| --max-descriptors | Глобальный лимит дескрипторов словаря | 50 000 |
| --pca | Размерность PCA; 0 отключает | 128 для CNN, 0 для классики |
| --kmeans | mini (MiniBatch), full (обычный OpenCV KMeans) | mini |
| --image-size | Классика: максимум длинной стороны | 640 |
| --nfeatures | Классика: целевое число ключевых точек | 1000 |
| --layer | Слой CNN | layer4 у ResNet50, features.8 у EfficientNet |
| --input-size | CNN: целевая короткая сторона | 288 |
| --device | auto, cpu, cuda | auto |
| --seed | Зерно случайности | 42 |
| -o, --output | Путь CSV (test) | results/predictions.csv |
| -i, --image | Входное фото (predict) | обязательный |
| -s, --save-dir | Папка графиков (predict) | results/predict |
| --no-show | Не открывать окно | показывать |

Параметры экстрактора и PCA из train запоминаются в модели, поэтому не нужно повторять их при test/predict. Если -m указан при train, используйте тот же -m при test/predict. Справка: python main.py --help, python main.py train --help. Для подробной ошибки: python main.py --log-level DEBUG train ...

## 4. Краткая архитектура

| Модуль | Назначение |
|---|---|
| data.py | read_image, class_id, DataLoader и LandmarksDataLoader: пути и истинные метки |
| extractors.py | FeatureExtractor.create; ClassicalExtractor; SIFT/ORB; CnnExtractorBase, ResNet50, EfficientNetB0 |
| bow.py | BagOfWords: PCA, словарь K-means, гистограмма, ML, save_model/load_model |
| visualization.py | Гистограмма с пятью выделенными частыми словами и совместное фото |
| main.py | CLI, генератор извлечения признаков, train/test/predict, логирование |

## 5. Математические алгоритмы

### 5.1. Классические признаки

Для SIFT/ORB длинная сторона ограничивается L=640: s=min(1,L/max(H,W)) - коэффициент масштабирования, новая высота - round(Ws), новая ширина - round(Hs), где round - округление для получения целого числа пикселей. Переход BGR→Gray: Y≈0.114B+0.587G+0.299R.

**SIFT.** Гауссово масштабное пространство L(x,y,σ)=G(σ)*I, где I - исходное изображение, G - гауссово ядро с размытием σ. Разность двух соседних размытий - DoG=L(x,y,kσ)−L(x,y,σ) приближает лапласиан; экстремумы дают ключевые точки. Уточняются положение, масштаб, направление градиента; окрестность делится на 4×4 ячейки с 8 корзинами градиентных направлений: 128 компонент. RootSIFT: r_j=sqrt(d_j/max(sum(d),ε)), где d - SIFT дескриптор. Сначала выполняется L1-нормировка, затем берётся корень. Для ненулевого дескриптора L2-норма равна 1. Это полезно при евклидовой кластеризации.

**ORB.** FAST(детектор углов) выявляет углы, BRIEF(бинарный дескриптор) сравнивает интенсивности пар пикселей; ориентация патча компенсирует поворот. На стандартном WTA_K=2 получаем 256 бит(каждый бит получается сравниванием 2-х пикселей), упакованных в 32 байта. Распаковка 
np.unpackbits даёт N×256 значений 0/1. Квадрат евклидова расстояния двух двоичных векторов равен расстоянию Хэмминга. Поэтому K-means можно применять к распакованным битам; центры, будучи средними, вещественны.

### 5.2. CNN: предобработка и выход выбранного слоя

ResNet50_Weights.IMAGENET1K_V2 и EfficientNet_B0_Weights.IMAGENET1K_V1 — фиксированные обученные веса ImageNet. Нейросеть не дообучается. Feature extractor torchvision возвращает выход заданного свёрточного слоя.

Обе сети получают RGB-фото:

1. Масштабирование: s=min(input_size/min(H,W),1024/max(H,W)); при обычном соотношении сторон короткая сторона input_size = 288, слишком длинная ограничена 1024.
2. При уменьшении INTER_AREA(усредняет пиксели), при увеличении INTER_LINEAR(билинейная, мягче). BGR→RGB(OpenCV читает в BGR, torchvision-модели обучены на RGB).
3. Нормировка под ImageNet: x'= (x/255−μ)/σ; μ=(0.485,0.456,0.406), σ=(0.229,0.224,0.225).
4. Формат тензора: HWC→CHW(torchvision ждёт каналы первыми), добавление batch-размерность: 1×3×H'×W', перенос на выбранное устройство.
5. eval / inference_mode / requires_grad_(False): параметры фиксированы, режим инференса(веса не меняются, сеть только считает признаки).
6. B=1 - одно изображение; C - число каналов слоя; H,W - размеры карты признаков. Выход B×C×Hf×Wf → Hf×Wf×C → N×C, N=Hf·Wf; L2-нормировка каждой строки d/max(||d||₂,ε).

| CNN | Архитектура | Слой | D | Для входа 288×384 |
|---|---|---|---:|---|
| ResNet-50 | Остаточные bottleneck-блоки y=x+F(x) | layer4 | 2048 | 9×12=108 дескрипторов |
| EfficientNet-B0 | MBConv, depthwise, SE, масштабирование архитектуры | features.8 | 1280 | 9×12=108 дескрипторов |

Обе карты имеют шаг по входу 32 пикселя; рецептивное поле каждой ячейки значительно шире шага. Другая геометрия входа или другой слой меняет число строк и, возможно, D. Приведение короткой стороны к 288 — осознанная адаптация официального preprocessing, чтобы не отрезать здание; нормировка соответствует ImageNet. EfficientNet-B0 компактнее, ResNet50 — альтернативная глубокая архитектура.

### 5.3. PCA(метод главных компонент)

До K-means для CNN по умолчанию уменьшаем D до 128. По тренировочным дескрипторам вычисляется среднее μ и главные направления E — собственные векторы ковариационной матрицы с наибольшими собственными числами. Проекция y=E(x−μ). cv2.PCACompute2 возвращает μ, E и собственные числа; cv2.PCAProject выполняет проекцию. Это уменьшает размерность и вычислительную нагрузку. PCA не обучается повторно на тесте; μ и E сохранены в модели. Нельзя гарантировать фиксированное сохранение дисперсии без измерения.

### 5.4. Словарь K-средних

Из trainval случайно выбираются до 500 фото, с каждого ≤50000/n дескрипторов, где n - число выбранных фото. Весь trainval затем участвует в обучении классификатора; test не участвует ни в PCA, ни в K-means.

Минимизируем функцию J=Σ_i min_j ||x_i−c_j||²₂, где xi - i-ый дескриптор, cj - j-ый центр(слово).для каждого xi берётся расстояние до ближайшего центра.Чем меньше J, тем плотнее точки вокруг своих центров.Инициализация k-means++; затем назначение ближайших центров и обновление центров средними. Обычный cv2.kmeans (full) повторяется до 100 итераций или критерия epsilon=1e−4, 3 попытки. MiniBatchKMeans (mini, default) использует мини-пакеты для снижения времени, оптимизирует тот же критерий приближённо. K=1000 — число визуальных слов, а не классов.

### 5.5. BoW-гистограмма

Для любого дескриптора d выбирается слово a=argmin_j ||d−c_j||². В программной реализации используем тождество ||d−c||²=||d||²+||c||²−2d·c. Первое слагаемое одинаково для всех центров, остаётся матричное умножение и argmin.

Далее n_j=Σ_i[a_i=j], h_j=n_j/N; при N=0 вектор нулевой. np.bincount с minlength=K даёт фиксированную длину. Например слова [0,0,1,3] при K=4 дают [0.5,0.25,0,0.25]. BoW игнорирует расположение слов. Индексы слов не означают классы.

### 5.6. Классификаторы

- linear_svm: линейный SVM (C=0.01, one-vs-rest). Ищет разделяющие гиперплоскости с максимальным зазором; регуляризация ограничивает веса. Признаки sqrt(h) и StandardScaler (среднее/ст. отклонение по train).
- svm: SVC с RBF exp(−γ||x−z||²), C=10. Позволяет нелинейную границу, многоклассовая схема one-vs-one.
- logreg: регуляризованная логистическая регрессия, C=0.1, предсказание вероятностей/классов по линейным scores; sqrt + StandardScaler.
- rf: 300 деревьев, bootstrap и случайный выбор признаков, усреднение вероятностей.
- knn: до 7 ближайших тренировочных гистограмм, взвешенное по расстоянию голосование, sqrt-преобразование.

sqrt(h) — преобразование Хеллингера, снижает доминирование частых слов; StandardScaler обучается только на train через sklearn Pipeline и сохраняется вместе с классификатором.

### 5.7. Accuracy и другие метрики

Accuracy=Ncorrect/Ntest. Строки матрицы ошибок — истинные классы, столбцы — предсказанные. Accuracy=trace(M)/sum(M). Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R). Если класс присутствует только в test, прогноз данного класса невозможен, и его примеры учитываются как ошибки. При нечитаемом файле программа сообщит путь и остановится: исправьте файл, чтобы не завышать Accuracy скрытым исключением.

## 6. Результаты экспериментов

Тестирование проводилось на выборке из 2354 изображений,
относящихся к 29 классам.

| Экстрактор | Классификатор | Слой CNN | Размер словаря | PCA | Accuracy |
|---|---|---|---:|---|---:|
| SIFT | Logistic Regression | — | 1000 | Нет | 61.21% |
| ORB | Logistic Regression | — | 1000 | Нет | 30.37% |
| ResNet-50 | Linear SVM | layer4 | 1000 | 128 | 71.71% |
| EfficientNet-B0 | Linear SVM | features.8 | 1000 | 128 | 83.64% |

Наилучший результат показала модель EfficientNet-B0
в сочетании с Linear SVM. Точность классификации
составила 83.64%.

Среди классических методов лучший результат показал SIFT
с точностью 61.21%. Нейросетевые экстракторы в проведённых
экспериментах обеспечили более высокое качество классификации.
