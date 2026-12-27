# Практическая работа № 3. Детектирование объектов на изображениях с использованием библиотеки OpenCV

Приложение для детектирования автомобилей (`CAR`) на одиночных изображениях, в последовательностях кадров и видеопотоках средствами модуля DNN библиотеки OpenCV (`cv2.dnn.readNetFromONNX`). Реализована поддержка трёх разнородных ONNX-детекторов: **YOLOv5s**, **YOLOX-s** и **NanoDet-Plus** (`NanoDet-m-plus-1.5x_416`).

---

## Содержание

1. [Постановка задачи и набор данных](#постановка-задачи-и-набор-данных)
2. [Модели: препроцессинг и постпроцессинг](#модели-препроцессинг-и-постпроцессинг)
3. [Программная реализация](#программная-реализация)
4. [Установка и запуск](#установка-и-запуск)
5. [Аргументы командной строки](#аргументы-командной-строки)
6. [Результаты экспериментов](#результаты-экспериментов)
7. [Выводы](#выводы)

---

## Постановка задачи и набор данных

Пусть входное изображение задано трёхканальной матрицей интенсивностей $I$ размера $H \times W \times 3$ (в формате BGR). **Задача детектирования объектов** заключается в построении отображения

$$\varphi: I \to B, \qquad B = \{b_k = ((x_1^k, y_1^k), (x_2^k, y_2^k), s^k, c^k)\},$$

где $(x_1^k, y_1^k)$ и $(x_2^k, y_2^k)$ — координаты левого верхнего и правого нижнего углов окаймляющего прямоугольника в пикселях исходного изображения, $s^k \in [0, 1]$ — достоверность наличия объекта, $c^k$ — класс объекта.

### Набор данных MOV03478

Используется [набор данных дорожного движения MOV03478](https://cloud.unn.ru/s/bQedkcPmyMcKT63):

| Характеристика | Значение |
|---|---:|
| Разрешение кадра | 640 × 480 |
| Количество кадров | 3 456 (`000000.jpg` – `003455.jpg`) |
| Всего размеченных объектов | 20 292 (`CAR`: 19 324, `BUS`: 968) |
| Кадры с `CAR` / без `CAR` | 3 408 / 48 |

Разметка хранится в файле `mov03478_bboxes.txt` в формате `<frame_id> <class> <x1> <y1> <x2> <y2>`. В соответствии с ТЗ при валидации оцениваются только объекты класса `CAR`; объекты `BUS` исключаются из эталонной разметки.

### Метрики качества

Степень перекрытия предсказанного прямоугольника $d$ и эталонного $g$ определяется мерой Intersection over Union:

$$\mathrm{IoU}(d, g) = \frac{|d \cap g|}{|d \cup g|} \in [0, 1].$$

В пределах каждого кадра предсказания сортируются по убыванию достоверности $s^k$. Для каждого предсказания ищется свободный эталонный прямоугольник с максимальным $\mathrm{IoU}$. Если $\mathrm{IoU} \ge \tau$ (по умолчанию $\tau = 0.50$), пара засчитывается как верное обнаружение ($TP$), а эталон помечается занятым. Несопоставленные предсказания формируют ложные срабатывания ($FP$), ненайденные эталоны — пропуски ($FN$).

По суммарным счётчикам на всём наборе вычисляются итоговые метрики:

$$\mathrm{TPR} = \frac{TP}{TP + FN}, \qquad \mathrm{FDR} = \frac{FP}{TP + FP}, \qquad F_1 = \frac{2\,TP}{2\,TP + FP + FN}.$$

---

## Модели: препроцессинг и постпроцессинг

Все три модели загружаются в OpenCV DNN через `cv2.dnn.readNetFromONNX` (бэкенд `DNN_BACKEND_OPENCV`, `DNN_TARGET_CPU`). При первом запуске ONNX-файлы автоматически загружаются в каталог `models/`.

| Параметр | `yolov5s` | `yolox_s` | `nanodet` |
|---|---|---|---|
| Архитектура | Anchor-based YOLO (v7.0) | Anchor-free YOLO (decoupled head) | Anchor-free GFL / DFL (`NanoDet-m-plus-1.5x_416`) |
| Вход сети | `640 × 640` | `640 × 640` | `416 × 416` |
| Letterbox и поля | По центру, `pad = 114` | Левый верхний угол, `pad = 114` | По центру, `pad = 0` |
| Порядок каналов | RGB | BGR | BGR |
| Нормализация | Деление на `255.0` | Без масштабирования (`[0, 255]`) | `(x - mean) / std` |

### 1. YOLOv5s (`yolov5s`)

**Препроцессинг:**
1. Пропорциональное масштабирование кадра к квадрату `640 × 640` с коэффициентом $r = \min(640 / W, 640 / H)$ и центрированным дополнением полями со значением `114` (для `640 × 480` добавляются поля по `80` пикселей сверху и снизу).
2. Перестановка каналов `BGR → RGB`, перевод в `float32` и нормировка делением на `255.0`.
3. Перестановка осей `HWC → NCHW` с получением тензора `(1, 3, 640, 640)`.

**Постпроцессинг:**
1. Выходной тензор имеет форму `(1, 25200, 85)`: для каждого из `25200` кандидатов заданы $(c_x, c_y, w, h)$ в пикселях входа `640 × 640`, оценка наличия объекта $p_{\mathrm{obj}}$ и вероятности 80 классов COCO $p_c$ (индекс `car` равен `2`).
2. Итоговая достоверность вычисляется как $s = p_{\mathrm{obj}} \cdot p_{\mathrm{car}}$. Кандидаты с $s < \mathrm{conf\_threshold}$ отбрасываются.
3. Координаты переводятся из $(c_x, c_y, w, h)$ в углы $(x_1, y_1, x_2, y_2)$, выполняется обратное проецирование на исходный кадр (вычитание отступов и деление на масштаб) с отсечением по границам $[0, W] \times [0, H]$.
4. Дубликаты подавляются с помощью `cv2.dnn.NMSBoxes` при пороге `nms_threshold`.

### 2. YOLOX-s (`yolox_s`)

**Препроцессинг:**
1. Пропорциональное масштабирование к `640 × 640` с размещением изображения в левом верхнем углу и дополнением свободной области значением `114` (для `640 × 480` — `160` пикселей снизу).
2. Порядок каналов **BGR** и диапазон значений `[0, 255]` сохраняются без изменений, выполняется перевод в `float32` и перестановка осей в `(1, 3, 640, 640)`.

**Постпроцессинг:**
1. Выходной тензор формы `(1, 8400, 85)` объединяет три уровня сетки с шагами $s \in \{8, 16, 32\}$ ($80^2 + 40^2 + 20^2 = 8400$ ячеек).
2. Для ячейки $(i, j)$ с шагом $s$ сырые смещения $(t_x, t_y, t_w, t_h)$ декодируются в координаты центра и размеры:
   $$c_x = (i + t_x)\,s, \quad c_y = (j + t_y)\,s, \quad w = s \exp(t_w), \quad h = s \exp(t_h).$$
3. Достоверность класса `car` вычисляется как $p_{\mathrm{obj}} \cdot p_{\mathrm{car}}$, после чего выполняются фильтрация по порогу, перевод в $(x_1, y_1, x_2, y_2)$, обратное масштабирование в исходный кадр и `cv2.dnn.NMSBoxes`.

### 3. NanoDet-Plus (`nanodet`)

**Препроцессинг:**
1. Пропорциональное масштабирование к `416 × 416` с центрированием и дополнением нулями (`pad = 0`, для `640 × 480` — поля по `52` пикселя сверху и снизу).
2. В порядке каналов **BGR** выполняется поканальная стандартизация: вычитается среднее $\mu = (103.53,\; 116.28,\; 123.675)$ и выполняется деление на $\sigma = (57.375,\; 57.12,\; 58.395)$.
3. Формируется 4D-тензор `(1, 3, 416, 416)`.

**Постпроцессинг:**
1. Сеть возвращает 6 тензоров — по два на каждый масштаб $s \in \{8, 16, 32\}$ (сетки $52 \times 52$, $26 \times 26$, $13 \times 13$): вероятности 80 классов формы `(N, 80)` и регрессионные логиты Distribution Focal Loss (DFL) формы `(N, 32)` (по 8 интервалов для 4 сторон: левой, верхней, правой и нижней).
2. После фильтрации ячеек по порогу достоверности для каждой стороны применяется `softmax` и вычисляется математическое ожидание расстояния до границы:
   $$d = s \sum_{k=0}^{7} k \cdot \frac{\exp(l_k)}{\sum_{m=0}^{7} \exp(l_m)}.$$
3. От центра ячейки $(c_x, c_y) = ((i + 0.5)\,s,\; (j + 0.5)\,s)$ восстанавливаются координаты углов:
   $$x_1 = c_x - d_{\text{left}}, \quad y_1 = c_y - d_{\text{top}}, \quad x_2 = c_x + d_{\text{right}}, \quad y_2 = c_y + d_{\text{bottom}}.$$
4. Координаты проецируются обратно на исходный кадр и фильтруются через `cv2.dnn.NMSBoxes`.

---

## Программная реализация

### Структура каталога `3_ObjectDetection`

```text
3_ObjectDetection/
├── main.py                    # CLI-парсер (cli_argument_parser) и точка входа main()
├── requirements.txt           # opencv-python, numpy
├── README.md                  # документация и отчёт
├── models/
│   ├── coco.names             # 80 классов COCO
│   └── *.onnx                 # загружаются автоматически при первом запуске
├── object_detection/
│   ├── __init__.py
│   ├── image_utils.py         # read_image, save_image, read_classnames, Image, Detection
│   ├── frame_io.py            # FrameReader (Video/Directory), FrameWriter (Video/Directory)
│   ├── weights.py             # get_weights_path (автозагрузка ONNX-весов)
│   ├── detectors.py           # ModelWrapper, YOLOv5Wrapper, YOLOXWrapper, NanoDetWrapper
│   ├── visualization.py       # draw_rectangles
│   ├── metrics.py             # load_ground_truth, compute_iou, calculate_frame_stats, evaluate_dataset, calculate_metrics
│   └── pipelines.py           # image_inference_pipeline, video_inference_pipeline, validation_pipeline
└── outputs/                   # примеры детекций и CSV-файлы с результатами валидации
```

### Основные модули и иерархия классов

```text
FrameReader                  FrameWriter                  ModelWrapper
├── DirectoryFrameReader     ├── DirectoryFrameWriter     ├── YOLOv5Wrapper
└── VideoFrameReader         └── VideoFrameWriter         ├── YOLOXWrapper
                                                          └── NanoDetWrapper
```

| Модуль | Классы и функции | Назначение |
|---|---|---|
| `main.py` | `cli_argument_parser`, `main` | Разбор аргументов CLI (режимы `image`, `video`, `validate`), настройка логирования и обработка ошибок |
| `image_utils.py` | `read_image`, `read_classnames`, `Image`, `Detection` | Чтение изображений и классов, препроцессинг (letterbox, нормализация, NCHW) и обратное проецирование координат |
| `frame_io.py` | `FrameReader`, `VideoFrameReader`, `DirectoryFrameReader`, `FrameWriter`, `VideoFrameWriter`, `DirectoryFrameWriter` | Фабрики `create`, пакетное чтение (`read_batch`, `batches`) и запись (`write_batch`, `write_all`, `release`) для видео и папок кадров |
| `weights.py` | `get_weights_path` | Поиск и автоматическая загрузка официальных ONNX-весов в `models/` |
| `detectors.py` | `ModelWrapper` (`set_input`, `inference`, `process_output`, `detect`, `create`) + 3 наследника | Загрузка ONNX через `cv2.dnn.readNetFromONNX`, прямой проход, декодирование и NMS |
| `visualization.py` | `draw_rectangles` | Отрисовка рамок, фоновой плашки и подписи `<КЛАСС>: <достоверность>` |
| `metrics.py` | `load_ground_truth`, `compute_iou`, `calculate_frame_stats`, `evaluate_dataset`, `calculate_metrics` | Чтение разметки `CAR`, жадное сопоставление по IoU, подсчёт `TP`, `FP`, `FN`, `TPR`, `FDR`, `F1` |
| `pipelines.py` | `image_inference_pipeline`, `video_inference_pipeline`, `validation_pipeline` | Сценарии обработки одиночного изображения, потока кадров/видео и валидации на датасете |

---

## Установка и запуск

Команды выполняются в PowerShell из каталога `NikolaevDA/3_ObjectDetection`. В эксперименте использовались Python 3.12, OpenCV 5.1.0 и NumPy 2.5.5.

### 1. Создание виртуального окружения

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --help
```

### 2. Режим `image` (одиночное изображение)

```powershell
.\.venv\Scripts\python.exe main.py image --model yolox_s --input Dataset\car_detection_dataset\imgs_MOV03478\001789.jpg --output outputs\yolox_s_001789.jpg
```

Пример результата работы `yolox_s` на кадре `001789.jpg` (найдены все автомобили, автобус справа корректно не размечен как `CAR`):

![Пример детектирования YOLOX-s на кадре 001789](outputs/yolox_s_001789.jpg)

### 3. Режим `video` (директория кадров или видеофайл)

```powershell
# Обработка директории кадров с сохранением в видеофайл MP4
.\.venv\Scripts\python.exe main.py video --model yolov5s --input Dataset\car_detection_dataset\imgs_MOV03478 --max-frames 100 --batch-size 8 --output outputs\sample_yolov5s.mp4

# Обработка видеофайла с сохранением размеченных кадров в директорию
.\.venv\Scripts\python.exe main.py video --model nanodet --input outputs\sample_yolov5s.mp4 --batch-size 8 --output outputs\annotated_frames
```

### 4. Режим `validate` (валидация на MOV03478 с расчётом TPR и FDR)

```powershell
.\.venv\Scripts\python.exe main.py validate --model yolox_s --confidence 0.20 --input Dataset\car_detection_dataset\imgs_MOV03478 --annotations Dataset\car_detection_dataset\mov03478_bboxes.txt --save-results outputs\yolox_s.csv
.\.venv\Scripts\python.exe main.py validate --model yolov5s --confidence 0.20 --input Dataset\car_detection_dataset\imgs_MOV03478 --annotations Dataset\car_detection_dataset\mov03478_bboxes.txt --save-results outputs\yolov5s.csv
.\.venv\Scripts\python.exe main.py validate --model nanodet --confidence 0.20 --input Dataset\car_detection_dataset\imgs_MOV03478 --annotations Dataset\car_detection_dataset\mov03478_bboxes.txt --save-results outputs\nanodet.csv
```

---

## Аргументы командной строки

| Аргумент | Режимы | По умолчанию | Описание |
|---|---|---|---|
| `--input` | все | обязателен | Путь к изображению, видеофайлу или каталогу кадров |
| `--model` | все | `yolov5s` | Модель: `yolov5s`, `yolox_s` или `nanodet` |
| `--weights` | все | автозагрузка | Локальный путь к ONNX-файлу модели |
| `--classes` | все | `models/coco.names` | Файл с названиями классов (по одному на строку) |
| `--target` | все | `CAR` | Целевой класс (`ALL` в `image`/`video` для всех классов) |
| `--confidence` | все | `0.20` | Порог достоверности в `(0, 1]` |
| `--nms` | все | `0.45` | Порог IoU для подавления немаксимумов |
| `--output` | все | не задан | Путь сохранения: файл/папка для `image`; `.mp4`/`.avi` или папка для `video`/`validate` |
| `--batch-size` | `video`, `validate` | `8` | Размер пачки при чтении кадров |
| `--max-frames` | `video`, `validate` | все кадры | Ограничение на число обрабатываемых кадров |
| `--stride` | `video`, `validate` | `1` | Шаг отбора кадров |
| `--annotations` | `validate` | обязателен | Путь к файлу разметки (`mov03478_bboxes.txt`) |
| `--iou` | `validate` | `0.50` | Минимальный IoU для зачёта TP |
| `--save-results` | `validate` | не задан | Путь для сохранения покадрового CSV |

---

## Результаты экспериментов

Оценка выполнена на полном наборе `MOV03478` (**3 456 кадров**, **19 324 объекта `CAR`**) на CPU (AMD Ryzen 5 2600) при `nms = 0.45`, `iou = 0.50`.

### Сравнение трёх моделей при пороге `confidence = 0.20`

| Модель | Вход | TP | FP | FN | TPR ↑ | FDR ↓ | F1 ↑ | Время (с) | FPS ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [YOLOX-s](outputs/yolox_s.csv) | `640×640` | **18 899** | 5 325 | **425** | **97.80%** | 21.98% | 86.80% | 650.46 | 5.31 |
| [NanoDet-Plus](outputs/nanodet.csv) | `416×416` | 18 887 | 11 496 | 437 | 97.74% | 37.84% | 75.99% | **112.67** | **30.67** |
| [YOLOv5s](outputs/yolov5s.csv) | `640×640` | 18 684 | **4 615** | 640 | 96.69% | **19.81%** | **87.67%** | 542.91 | 6.37 |

### Влияние порога достоверности (на примере NanoDet-Plus)

| Конфигурация | TP | FP | FN | TPR | FDR | F1 | Время (с) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [NanoDet-Plus, `conf = 0.20`](outputs/nanodet.csv) | 18 887 | 11 496 | 437 | **97.74%** | 37.84% | 75.99% | 112.67 | 30.67 |
| [NanoDet-Plus, `conf = 0.40`](outputs/nanodet_conf040.csv) | 14 113 | **1 842** | 5 211 | 73.03% | **11.55%** | **80.01%** | 118.49 | 29.17 |

---

## Выводы

1. **Максимальная полнота (`TPR`)** достигнута у **YOLOX-s** — **97.80%** (18 899 из 19 324 автомобилей, 425 пропусков) при умеренной доле ложных срабатываний `FDR = 21.98%`.
2. **Лучший баланс полноты и точности (`F1` и `FDR`)** при пороге `0.20` показала **YOLOv5s** — `F1 = 87.67%`, `FDR = 19.81%`, `TPR = 96.69%`.
3. **Максимальная скорость на CPU** у **NanoDet-Plus** — **30.67 FPS** (обработка в реальном времени без GPU, почти в 5–6 раз быстрее YOLO-моделей) при высокой полноте `TPR = 97.74%`, однако ценой повышенного `FDR = 37.84%`. Повышение порога до `0.40` снижает `FDR` более чем втрое (до `11.55%`) и увеличивает `F1` до `80.01%`, но снижает полноту до `73.03%`.
