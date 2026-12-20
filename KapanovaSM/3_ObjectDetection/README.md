# Практическая работа №3. Детектирование объектов на изображениях с использованием библиотеки OpenCV

Приложение выполняет детектирование объектов на одном изображении, в видеопотоке или в последовательности
кадров с использованием обученных нейронных сетей. Вывод сетей реализован модулем DNN библиотеки OpenCV.
В работе рассмотрены три модели COCO: YOLOv5s, YOLOv8s и YOLO11n.

На размеченной последовательности кадров дорожного движения вычисляются метрики TPR и FDR для класса
CAR. Метрики считаются по пересечению предсказанных прямоугольников с разметкой по IoU.

## Постановка задачи

Детектор для каждого кадра возвращает набор окаймляющих прямоугольников. Для каждого прямоугольника
определяются класс объекта и достоверность детектирования.

Необходимо:

1. Реализовать предобработку изображений и постобработку выходов каждой модели.
2. Реализовать тестовый режим для одного изображения, видео или директории кадров.
3. Реализовать валидационный режим с загрузкой разметки и вычислением TPR и FDR.
4. Сохранить визуальные результаты и подготовить описание реализации.

Модельные веса обучены на наборе COCO и не дообучаются на предоставленном датасете. Из класса COCO
выбирается только автомобиль с идентификатором 2.

## Набор данных

Датасет расположен в:

```text
car_detection_dataset/
├── imgs_MOV03478/
└── mov03478_bboxes.txt
```

Последовательность содержит 3456 кадров с разрешением 640 × 480. Формат строки разметки:

```text
<id кадра> <класс> <x1> <y1> <x2> <y2>
```

Координаты задают левый верхний и правый нижний углы прямоугольника. В работе используется только класс
`CAR`.

## Структура проекта

```text
3_ObjectDetection/
├── main.py                  # точка входа, выбор режима и интеграция компонентов
├── cli.py                   # разбор аргументов командной строки
├── data/                    # примерные данные по желанию пользователя
├── image_utils.py           # чтение изображения и подготовка blob
├── frame_io.py              # читатели и писатели кадров
├── models.py                # ModelWrapper и YoloModel
├── visualization.py         # отрисовка прямоугольников
├── pipelines.py             # pipeline одного изображения и видео
├── metrics.py               # разметка, IoU, TP, FP, FN, TPR и FDR
├── coco.names               # имена классов COCO
├── yolo11n.onnx             # экспортированная модель YOLO11n
├── yolov5su.onnx            # экспортированная модель YOLOv5s
├── yolov8s.onnx             # экспортированная модель YOLOv8s
├── requirements.txt
├── README.md
└── car_detection_dataset/
```

| Модуль | Класс или функция | Назначение |
| --- | --- | --- |
| `image_utils.py` | `Image`, `read_image`, `read_classnames` | Чтение изображений и подготовка входного blob |
| `frame_io.py` | `FrameReader`, `DirectoryFrameReader`, `VideoFrameReader` | Пакетное чтение кадров |
| `frame_io.py` | `FrameWriter`, `DirectoryFrameWriter`, `VideoFrameWriter` | Сохранение кадров в файлы или видео |
| `models.py` | `ModelWrapper` | Общая загрузка ONNX-модели через `cv2.dnn` |
| `models.py` | `Rectangle`, `Detection` | Типы координат и детектированного объекта |
| `models.py` | `YoloModel` | Предобработка и постобработка YOLO-моделей |
| `visualization.py` | `draw_rectangles` | Отрисовка рамки, класса и достоверности |
| `metrics.py` | `load_ground_truth`, `calculate_iou` | Загрузка разметки и вычисление IoU |
| `metrics.py` | `calculate_frame_stats`, `evaluate_dataset` | Подсчет TP, FP, FN и суммирование по кадрам |
| `metrics.py` | `calculate_metrics` | Вычисление TPR и FDR |
| `pipelines.py` | `image_inference_pipeline`, `video_inference_pipeline` | Инференс изображения и последовательности кадров |
| `cli.py` | `cli_argument_parser` | Аргументы командной строки |
| `main.py` | `main` | Выбор режима, обработка ошибок и логирование |

## Модели

Все три сети являются детекторами семейства YOLO, обученными на наборе COCO. Входной размер сетей —
640 × 640 пикселей.

Общий путь инференса:

1. Изображение читается и масштабируется до 640 × 640.
2. Выполняется преобразование BGR -> RGB.
3. Пиксели нормализуются к диапазону [0, 1].
4. `cv2.dnn.blobFromImage` создает тензор `1 × 3 × 640 × 640`.
5. Выполняется прямой проход через `cv2.dnn.readNet`.
6. Выход декодируется, фильтруется по классу и достоверности.
7. Прямоугольники подавляются методом NMS.

### YOLOv5s

Экспортированный файл: `yolov5su.onnx`. В работе используем формат вывода Ultralytics YOLOv5 с размером
выхода `1 × 84 × 8400`.

Каждая строка выходной матрицы содержит:

```text
cx cy width height + 80 достоверностей классов
```

Предобработка: RGB, нормализация `1 / 255`, вход `640 × 640`. Метод выбирает наиболее вероятный класс,
оставляет только class ID 2 и применяет порог достоверности и NMS.

### YOLOv8s

Экспортированный файл: `yolov8s.onnx`. Модель не использует якоря, выход имеет размер
`1 × 84 × 8400`: 4 координаты и 80 достоверностей классов.

Предобработка такая же, как у YOLOv5/YOLO11: RGB и масштабирование в диапазон [0, 1]. Выходная матрица
транспонируется в форму `8400 × 84`, после чего координаты и достоверности декодируются и фильтруются.

### YOLO11n

Экспортированный файл: `yolo11n.onnx`. YOLO11n является наиболее легкой моделью из выбранных.
Формат выхода анкер-фри совпадает с YOLOv8: `1 × 84 × 8400`.

Матрица транспонируется в `8400 × 84`. Первые 4 столбца описывают координаты прямоугольника,
остальные содержат достоверности классов COCO. Далее выбирается класс `car`, применяется порог
достоверности и NMS.

### Общая постобработка

Для каждой модели выполняется:

1. Отбрасывание детекций с достоверностью ниже `--confidence`.
2. Оставление только class ID 2 — автомобиля.
3. Масштабирование координат из 640 × 640 в размер исходного кадра.
4. Ограничение координат границами кадра.
5. NMS по порогу `--iou`.

## Оценка качества

Для двух прямоугольников $A$ и $B$ используется:

$$
\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

`calculate_frame_stats` сопоставляет детекции с разметкой кадра. Детекция считается TP, если найдена
разметка с IoU не меньше `--iou-metric`. Одно прямоугольное описание разметки может быть сопоставлено
только с одной детекцией.

$$
\mathrm{TPR}=\frac{TP}{TP+FN},\qquad
\mathrm{FDR}=\frac{FP}{TP+FP}
$$

- TPR показывает долю машин из разметки, которые нашла модель.
- FDR показывает долю ложных детекций среди всех детекций.

## Установка

```powershell
py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Основные зависимости: `opencv-python`, `numpy`, `ultralytics`. Пакет Ultralytics нужен для экспорта
моделей и не используется в runtime-инференсе после получения ONNX-файла.

## Экспорт моделей

```powershell
& .\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolov5su.pt').export(format='onnx', imgsz=640, opset=12, simplify=True)"
& .\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolov8s.pt').export(format='onnx', imgsz=640, opset=12, simplify=True)"
& .\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=640, opset=12, simplify=True)"
```

## Запуск

Команды запускаются из директории `3_ObjectDetection`.
Для демонстрации сначала перейдите в папку проекта:

```powershell
Set-Location D:\cv-practice\cv-practice\KapanovaSM\3_ObjectDetection
```

### Одно изображение

Демонстрация на экране:

```powershell
& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478\000000.jpg --model yolo11n.onnx --model-type yolo11 --classes coco.names --confidence 0.25
```

Результат сохраняется в файл `result.jpg` в текущей папке `3_ObjectDetection`:

```powershell
& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478\000000.jpg --model yolo11n.onnx --model-type yolo11 --classes coco.names --output result.jpg
```

### Последовательность кадров

Сохранение в видео:

```powershell
& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478 --model yolo11n.onnx --model-type yolo11 --classes coco.names --output results.mp4
```

Сохранение отдельных кадров:

```powershell
& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478 --model yolo11n.onnx --model-type yolo11 --classes coco.names --output result_frames
```

### Валидация

Команды печатают метрики `TP`, `FP`, `FN`, `TPR` и `FDR` в терминале.
По желанию можно сохранить кадры с детекциями: для `.mp4` используется файл,
для папки — отдельные изображения.

```powershell
& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478 --model yolov5su.onnx --model-type yolov5 --classes coco.names --ground-truth car_detection_dataset\mov03478_bboxes.txt --mode evaluate --confidence 0.25 --iou-metric 0.5

& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478 --model yolov8s.onnx --model-type yolov8 --classes coco.names --ground-truth car_detection_dataset\mov03478_bboxes.txt --mode evaluate --confidence 0.25 --iou-metric 0.5

& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478 --model yolo11n.onnx --model-type yolo11 --classes coco.names --ground-truth car_detection_dataset\mov03478_bboxes.txt --mode evaluate --confidence 0.25 --iou-metric 0.5
```

Сохранение одного файла с видео при валидации YOLO11n:

```powershell
& .\.venv\Scripts\python.exe main.py --input car_detection_dataset\imgs_MOV03478 --model yolo11n.onnx --model-type yolo11 --classes coco.names --ground-truth car_detection_dataset\mov03478_bboxes.txt --mode evaluate --confidence 0.25 --iou-metric 0.5 --output evaluation_result.mp4
```

Для сохранения видео в режиме валидации используется `--output results.mp4`.

Для формата `MP4` запись выполняется в два этапа: кадры сначала сохраняются во временное
видео MJPG, затем библиотека `imageio-ffmpeg` кодирует результат в H.264 с разрешением
`yuv420p` и флагом `+faststart`. Итоговый файл корректно открывается стандартными видео-
проигрывателями Windows.

## Аргументы командной строки

| Аргумент | Описание |
| --- | --- |
| `--input` | Изображение, видео или директория кадров |
| `--model` | Путь к ONNX-модели |
| `--model-type` | Формат вывода: `yolov5`, `yolov8`, `yolo11` |
| `--classes` | Файл имен классов COCO |
| `--mode` | `test` или `evaluate` |
| `--ground-truth` | Файл разметки для валидации |
| `--output` | `.jpg/.png` для изображения, директория для кадров или `.mp4/.avi` для видео |
| `--confidence` | Порог достоверности детекции |
| `--iou` | Порог NMS |
| `--iou-metric` | Порог IoU сопоставления с разметкой |
| `--batch-size` | Размер пачки чтения кадров |
| `--device` | `cpu` или `cuda` |

Для видеокарты NVIDIA параметр `--device cuda` включает CUDA-бэкенд OpenCV DNN. Стандартный пакет
`opencv-python` на Windows может не поддерживать CUDA; для GPU требуется сборка OpenCV с CUDA/CUDNN.

Проверка доступности GPU:

```powershell
& .\.venv\Scripts\python.exe -c "import cv2; print(cv2.cuda.getCudaEnabledDeviceCount())"
```

## Результаты

Замеры выполнены на последовательности `imgs_MOV03478` из 3456 кадров. Параметры одинаковы для всех
трех моделей: порог достоверности `0.25`, порог NMS `0.45`, порог IoU сопоставления `0.5`.
Инференс выполнялся на CPU.

| Модель | TP | FP | FN | TPR | FDR |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5s | 17957 | 3627 | 1367 | 0.929259 | 0.168041 |
| YOLOv8s | 18000 | 4121 | 1324 | 0.931484 | 0.186294 |
| YOLO11n | 18243 | 4167 | 1081 | 0.944059 | 0.185944 |

Лучшая модель по TPR: `YOLO11n`. Она обнаружила 18243 объекта разметки из 19324, пропустив 1081 машину.
Наименьший FDR показала YOLOv5s — 0.168041.

Видео с визуализацией сохранено в [results.mp4](results.mp4).
