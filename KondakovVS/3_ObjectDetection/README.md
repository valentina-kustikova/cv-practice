# Практическая работа №3. Детектирование объектов

## Постановка задачи

Цель работы — разработать приложение для детектирования объектов на изображениях и кадрах видеопотока с использованием обученной нейронной сети средствами модуля DNN библиотеки OpenCV.

- Набор данных: 3456 кадров (640×480) из видео дорожного движения, разметка — `mov03478_bboxes.txt`. Строка разметки: `<id кадра> <класс> <x1> <y1> <x2> <y2>`.
- Классы разметки: CAR (19324 объекта) и BUS (968 объектов); в работе оценивается только класс CAR.
- Режимы запуска: `image` — одно изображение, `video` — видеофайл или папка с кадрами, `validate` — проверка на размеченном наборе с расчётом TPR и FDR.
- Метрики: TPR = TP / (TP + FN), FDR = FP / (TP + FP). Объект считается найденным, если IoU с размеченным прямоугольником не меньше 0.5.

## Использованные модели

| Модель | Семейство | Вход | Выход | Классы | Файл |
| --- | --- | --- | --- | --- | --- |
| YOLOv8n | YOLOv8 (Ultralytics) | 640×640 | `(1, 84, 8400)` | 80 (COCO) | `models/yolov8n.onnx` |
| YOLOv8s | YOLOv8 (Ultralytics) | 640×640 | `(1, 84, 8400)` | 80 (COCO) | `models/yolov8s.onnx` |
| YOLOv8m | YOLOv8 (Ultralytics) | 640×640 | `(1, 84, 8400)` | 80 (COCO) | `models/yolov8m.onnx` |

Модели обучены на COCO и используются без дообучения; из 80 классов для оценки берётся `car`. YOLOv8n и YOLOv8s получены экспортом весов Ultralytics в ONNX (opset 12, `imgsz=640`); YOLOv8m — готовый ONNX-экспорт тех же официальных весов (opset 17, `imgsz=640`) из репозитория [cabelo/yolov8](https://huggingface.co/cabelo/yolov8). Все модели загружаются через `cv2.dnn.readNetFromONNX`; препроцессинг и постобработка для трёх моделей одинаковы.

## Препроцессинг и постобработка

### Препроцессинг (одинаков для YOLOv8n и YOLOv8s)

1. Кадр читается в BGR.
2. Letterbox: масштаб `min(640 / ширина, 640 / высота)`, изображение вписывается в квадрат 640×640, свободные поля заполняются серым (114).
3. BGR → RGB (модель обучена на RGB).
4. Значения пикселей делятся на 255 (диапазон `[0, 1]`), без вычитания среднего.
5. HWC → CHW и добавление размерности батча: `(1, 3, 640, 640)`.
6. Блоб передаётся в сеть методом `setInput`, выполняется прямой проход `forward`.

### Постобработка (одинакова для YOLOv8n и YOLOv8s)

1. Выход `(1, 84, 8400)` приводится к виду `(8400, 84)`: 8400 предсказаний, в каждом 4 координаты и 80 оценок классов.
2. Класс объекта — `argmax` по 80 оценкам, достоверность — максимальная оценка. Отдельной objectness-оценки у YOLOv8 нет, поэтому score = вероятность класса.
3. Отбрасываются предсказания с достоверностью ниже порога `--conf` (по умолчанию 0.25).
4. Координаты `cx, cy, w, h` переводятся в `x1, y1, x2, y2` и масштабируются обратно в координаты исходного кадра делением на коэффициент letterbox; координаты обрезаются по границам кадра.
5. Выполняется подавление не-максимумов отдельно для каждого класса (`cv2.dnn.NMSBoxes`, порог `--nms`, по умолчанию 0.45).
6. Результат — список объектов с классом, достоверностью и прямоугольником в координатах кадра.

## Запуск

### 1. Установить зависимости

```powershell
cd .\KondakovVS\3_ObjectDetection
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python main.py --help
```

### 2. Подготовить данные

Скачайте [набор данных](https://cloud.unn.ru/s/bQedkcPmyMcKT63) и распакуйте архив в папку `dataset`:

```powershell
New-Item -ItemType Directory -Force .\dataset | Out-Null
tar.exe -xf .\car_detection_dataset.zip -C .\dataset
Get-ChildItem -LiteralPath .\dataset\car_detection_dataset -Name
```

Внутри должны быть папка `imgs_MOV03478` с кадрами и файл `mov03478_bboxes.txt`.

### 3. Модели

Готовые файлы `models/yolov8n.onnx`, `models/yolov8s.onnx` и `models/yolov8m.onnx` поставляются вместе с работой. 

### 4. Детектирование на одном изображении

```powershell
& $python main.py image --model .\models\yolov8n.onnx --classes .\models\coco.names --input .\dataset\car_detection_dataset\imgs_MOV03478\000000.jpg --output .\results\frame000000.jpg
```

В терминал выводятся класс, достоверность и координаты каждого объекта; при указании `--output` сохраняется изображение с отрисованными прямоугольниками, подписями класса и достоверности.

### 5. Детектирование на видео или последовательности кадров

```powershell
& $python main.py video --model .\models\yolov8n.onnx --classes .\models\coco.names --input .\dataset\car_detection_dataset\imgs_MOV03478 --output .\results\video_frames --batch 8 --limit 100
```

`--input` — видеофайл или папка с кадрами, `--output` — папка для кадров или файл `.mp4`; если `--output` не указан, результаты только подсчитываются.

### 6. Проверка качества (TPR и FDR)

```powershell
& $python main.py validate --model .\models\yolov8n.onnx --classes .\models\coco.names --input .\dataset\car_detection_dataset\imgs_MOV03478 --gt .\dataset\car_detection_dataset\mov03478_bboxes.txt --target-class CAR --iou 0.5
```

## Результаты проверки

| Модель | TPR | FDR | TP | FP | FN | Кадров |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 93.14% | 17.38% | 17998 | 3787 | 1326 | 3456 |
| YOLOv8s | 96.46% | 21.64% | 18640 | 5149 | 684 | 3456 |
| YOLOv8m | 96.23% | 22.21% | 18595 | 5310 | 729 | 3456 |

Все три модели проверены без дообучения на одних и тех же кадрах: класс `CAR`, `--conf 0.25`, `--nms 0.45`, `--iou 0.5`.

## Программная реализация

| Файл | Назначение |
| --- | --- |
| `main.py` | `cli_argument_parser`, `draw_rectangles`, `image_inference_pipeline`, `video_inference_pipeline`, `run_image`, `run_video`, `run_validate`, обработка ошибок и логирование. |
| `detector.py` | `read_image`, `read_classnames`, класс `Image` (letterbox и блоб), `Detection`, абстрактный `ModelWrapper` (`set_input`, `inference`, `process_output`, `predict`) и `YoloV8Model`. |
| `frames.py` | `Frame`, `FrameReader` и наследники `DirectoryFrameReader`, `VideoFrameReader`; `FrameWriter` и наследники `DirectoryFrameWriter`, `VideoFrameWriter`; фабрики `create_frame_reader` и `FrameWriter.create`. |
| `metrics.py` | `load_ground_truth`, `iou`, `calculate_frame_stats`, `evaluate_dataset`, `calculate_metrics`. |

Ключевые классы и функции:

- `read_image` — чтение изображения через `imdecode` (не ломается на не-ASCII путях); `read_classnames` — чтение имён классов по одному в строке;
- `Image` — letterbox, нормализация, преобразование в четырёхмерный блоб для OpenCV DNN и обратный пересчёт координат;
- `ModelWrapper` — общий интерфейс: `set_input`, `inference`, `process_output`, `predict`; `YoloV8Model` — декодирование выхода, порог достоверности и NMS;
- `FrameReader` / `VideoFrameReader` / `DirectoryFrameReader` — чтение кадров пачками; `FrameWriter` / `DirectoryFrameWriter` / `VideoFrameWriter` — запись результатов, `write_batch`, `write_all`, `release`;
- `image_inference_pipeline`, `video_inference_pipeline` — обработка одного изображения и последовательности кадров;
- `load_ground_truth`, `calculate_frame_stats`, `evaluate_dataset`, `calculate_metrics` — загрузка разметки, сопоставление по IoU, агрегация TP/FP/FN и расчёт TPR/FDR;
- `draw_rectangles` — отрисовка прямоугольников, подписей класса и достоверности.
