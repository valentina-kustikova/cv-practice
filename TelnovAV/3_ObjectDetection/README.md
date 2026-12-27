# Практическая работа №3 — детектирование объектов с OpenCV DNN

## 1. Цель

Разработать приложение, которое на изображении, в последовательности кадров или видео обнаруживает автомобили с помощью предобученных нейросетей. Для размеченного набора данных вычислить TPR и FDR.Используются готовые ONNX-модели, а результатом является множество окаймляющих прямоугольников разных объектов в одном кадре.

Реализованы три модели, обученные на COCO: YOLOv5n, YOLOX-S и NanoDet-Plus. Программа оставляет только класс CAR (car, индекс 2 в COCO). BUS, truck и остальные классы не включаются в прогноз.

## 2. Установка и размещение

```text
3_ObjectDetection/
├── car_detection_dataset/             
│   ├── imgs_MOV03478/
│   │   ├── 000000.jpg
│   │   ├── 000001.jpg
│   │   └── ... 003455.jpg
│   └── mov03478_bboxes.txt
├── models/                            
│   ├── yolov5n.onnx
│   ├── yolox.onnx
│   └── nanodet.onnx
├── examples/                          
├── coco.names
├── main.py
├── image.py
├── models.py
├── frames.py
├── metrics.py
├── results/                           # CSV, JSON, изображение и видео
├── requirements.txt
└── README.md
```

В исходном датасете 3456 JPEG, размеры 640×480, 20 292 строки разметки (19 324 CAR и 968 BUS). ID кадров 0–3455. Не на всех кадрах есть CAR: отсутствие строки о CAR считается отсутствием эталонной машины, а не причиной пропустить кадр.

Установка выполняется один раз:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

При Python 3.11 замени -3.12 на -3.11. Можно активировать окружение:
```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Запуск

### 3.1. Одиночное изображение (режим image)

```powershell
python main.py image -e yolox -i examples/000000.jpg -o results/yolox.jpg --show
python main.py image -e yolov5n -i examples/000000.jpg -o results/yolov5n.jpg --show
python main.py image -e nanodet -i examples/000000.jpg -o results/nanodet.jpg --show
```

Без --show программа только сохранит результат. Можно подставить любой путь к фото. В терминале будут класс, confidence, x1 y1 x2 y2 каждой машины; CSV сохраняется в results. Опция -o допускает файл JPG/PNG или директорию.

### 3.2. Папка кадров и видео (режим video)

Первые 100 кадров, сохранить отдельными JPEG:

```powershell
python main.py video -e yolox -i car_detection_dataset/imgs_MOV03478 -o results/yolox_frames --limit 100
```

Та же последовательность в одном видео MP4 (при --fps 25):

```powershell
python main.py video -e yolov5n -i car_detection_dataset/imgs_MOV03478 -o results/traffic.mp4 --limit 100 --fps 25
```

Обработать собственный видеофайл:
```powershell
python main.py video -e yolox -i "C:/Videos/traffic.mp4" -o results/traffic_detected.mp4
```

AVI также поддерживается. Если убрать --limit, обработаются все кадры. Без -o визуализации не сохраняются, но CSV с прямоугольниками всё равно записывается. Опция --show предназначена только для image.

### 3.3. Валидация (режим validate)

**Быстрая проверка всех моделей**: каждый 50-й кадр, 70 кадров с ID 0, 50, …, 3450; отдельные отчёты и CSV отлаживаются без ожидания тысяч выводов:

```powershell
python main.py validate -e yolov5n --step 50 --report results/yolov5n_sample.json --predictions results/yolov5n_sample.csv
python main.py validate -e yolox --step 50 --report results/yolox_sample.json --predictions results/yolox_sample.csv
python main.py validate -e nanodet --step 50 --report results/nanodet_sample.json --predictions results/nanodet_sample.csv
```

**Полноценная оценка по всем 3456 кадрам**:

```powershell
python main.py validate -e yolov5n
python main.py validate -e yolox
python main.py validate -e nanodet
```

Во всех этих командах -i, -g, -m, -c могут быть опущены, поскольку уже заданы пути к датасету, аннотациям, весам и coco.names относительно main.py. Полный вариант команды с явными путями:

```powershell
python main.py validate -e yolox -m models/yolox.onnx -c coco.names -i car_detection_dataset/imgs_MOV03478 -g car_detection_dataset/mov03478_bboxes.txt --iou 0.5 --confidence 0.25 --nms 0.45
```

Сохранить первые 100 размеченных кадров при оценке:
```powershell
python main.py validate -e yolox --limit 100 -o results/validated_frames --report results/yolox_first100.json --predictions results/yolox_first100.csv
```

Валидацию можно запускать и на видео, если его кадры точно соответствуют ID исходной разметки. Для видео, начинающегося с кадра 200, задать --start-id 200. Обычное видео из интернета оценивать по этой разметке нельзя.

Полная валидация на CPU может занять минуты или десятки минут. Каждые 50 обработанных кадров выводится прогресс и FPS. --step и --limit влияют на количество кадров в метрике: если они заданы, это неполная выборка.

### Аргументы

| Параметр | Значение |
|---|---|
| mode | image / video / validate |
| -e, --model-type | yolov5n / yolox (по умолчанию) / nanodet |
| -m, --model | ONNX-файл выбранной архитектуры; models/<model-type>.onnx |
| -c, --classes | coco.names, 80 классов в порядке выходов COCO |
| -i, --input | фото, папка кадров или видео |
| -g, --ground-truth | текстовый файл разметки |
| -o, --output | изображение, директория кадров или видео (опционально) |
| --predictions | CSV: frame_id, class, confidence, x1, y1, x2, y2 |
| --report | JSON: TP, FP, FN, TPR, FDR, настройки |
| --confidence | минимальная уверенность; 0.25 |
| --nms | порог IoU подавления повторных рамок; 0.45 |
| --iou | порог IoU при оценке с GT; 0.5 |
| --batch-size | кадров в одной пачке чтения; 8 |
| --step | обработка каждого N-го кадра; 1 |
| --limit | максимум обработанных кадров; без ограничения |
| --threads | количество потоков OpenCV; 4 |
| --fps | частота записываемого видео (по умолчанию FPS входа или 25 для папки, делённый на step) |
| --start-id | первый ID в видео; 0 |
| --show | показать окно на одном фото |
| --debug | полный traceback при ошибке |

Важно: -e выбирает алгоритм декодирования; -m выбирает весовой файл. Они должны соответствовать друг другу. Например, нельзя подставлять YOLOv8 вместо YOLOv5n: у них разные выходные тензоры.

## 4. Программная реализация

| Файл | Содержание |
|---|---|
| image.py | read_image, write_image, read_classnames, Image (letterbox, blob, обратное преобразование), draw_rectangles |
| models.py | ModelWrapper, фабрика create, YOLOv5, YOLOX, NanoDet, общий отбор и NMS |
| frames.py | FrameReader, VideoFrameReader, DirectoryFrameReader; FrameWriter, DirectoryFrameWriter, VideoFrameWriter; фабрики, чтение/запись пакетами |
| metrics.py | load_ground_truth, iou, calculate_frame_stats, calculate_metrics, evaluate_dataset |
| main.py | cli_argument_parser, image_inference_pipeline, video_inference_pipeline, main, CSV, JSON и логирование |

Данные читаются небольшими пачками, по умолчанию 8 кадров. Внутри пачки каждый кадр проходит нейросеть отдельно (модели имеют batch=1). Итераторы и генераторы позволяют не хранить всю последовательность в оперативной памяти. Валидация сравнивает предсказания с аннотациями именно по ID исходного кадра. В CSV записываются все найденные машины, даже если они позже признаны FP при оценке.

## 5. Математическая часть

### 5.1. Общий препроцессинг: letterbox

Пусть исходный кадр имеет ширину W и высоту H; сеть требует квадрат S×S. Вычислим

$$r=\min(S/W,S/H),\qquad W'=\lfloor Wr\rfloor,\ H'=\lfloor Hr\rfloor.$$

Изображение масштабируется до W'×H' билинейной интерполяцией (cv2.resize) и помещается на квадратный фон. При центрировании смещения равны $l=\lfloor(S-W')/2\rfloor$ и $t=\lfloor(S-H')/2\rfloor$. Учёт фактического округления: $s_x=W'/W$, $s_y=H'/H$.

Вычислительное представление — массив float32 NCHW размера 1×3×S×S. OpenCV загружает BGR, наши модели в используемых вариантах получают RGB. blobFromImage преобразует оси HWC в CHW и добавляет ось batch. В YOLOv5 нормируем делением на 255; YOLOX получает значения 0…255; NanoDet использует поканальную стандартизацию.

После получения прямоугольников в координатах входа сети возвращаемся к исходной системе:
$$x=(x'-l)/s_x,\qquad y=(y'-t)/s_y.$$
Для обеих угловых точек. Затем clip ограничивает x интервалом [0,W], y — [0,H]. Невалидные рамки с нулевой площадью отбрасываются.

### 5.2. YOLOv5n (Ultralytics, v7.0)

- Вход RGB 640×640, симметричный letterbox, заполнение 114, нормировка x/255.
- Одностадийная anchor-based сеть. В используемом экспорте выход (1,25200,85): 25200 кандидатов, 4 координаты центра и размеров, objectness, 80 значений уверенности класса. Размерности сеток:
  $3(80^2+40^2+20^2)=25200$ (по три anchor на ячейку).
- Экспорт уже декодировал координаты в пиксели входа и применил нужные sigmoid. Повторно sigmoid и декодирование исходных anchor не нужны.
- Для класса j итоговая уверенность $q_j=o\,p_j$ (objectness умножить на оценку класса).
- Координаты из $(c_x,c_y,w,h)$ преобразуются в углы: $(c_x-w/2,c_y-h/2,c_x+w/2,c_y+h/2)$.
- Затем отбор CAR, порог confidence, обратный letterbox и NMS.

### 5.3. YOLOX-S (OpenCV Zoo, 2022nov)

- Вход RGB 640×640, фон 114; кадр помещается в левый верхний угол (l=t=0). Числа float32 0…255, без деления на 255. Эта схема повторяет preprocessing именно демо OpenCV Zoo, а не произвольный экспорт YOLOX.
- Anchor-free: на трёх уровнях feature map шаги 8, 16 и 32. Кандидатов $80^2+40^2+20^2=8400$, выход (1,8400,85).
- Для ячейки с индексами (g_x,g_y) и stride s модель возвращает смещения и логарифмы размеров $(u,v,a,b)$:
$$c_x=(u+g_x)s,\quad c_y=(v+g_y)s,\quad w=e^a s,\quad h=e^b s.$$
- Сетку создаёт numpy.meshgrid, порядок — построчный, по каждому уровню. Objectness и 80 вероятностных оценок классов уже содержатся в выходе, их произведение вычисляется как у YOLOv5. Преобразование центра в углы и последующие шаги общие.
- В отличие от YOLOv5 здесь декодирование сетки нужно выполнять самостоятельно.

### 5.4. NanoDet-Plus-M 1.5x 416 (OpenCV Zoo, 2022nov)

- Вход RGB 416×416, симметричный letterbox с чёрным фоном; поканальная нормировка
  $I'_c=(I_c-\mu_c)/\sigma_c$.
  Используем ровно параметры официальной Python-демонстрации Zoo: mean=(103.53,116.28,123.675), std=(57.375,57.12,58.395).
- Три уровня экспортированной сети: feature maps 52×52, 26×26, 13×13, шаги 8,16,32. Выходы попарно (1,N,80) — оценки классов, (1,N,32) — регрессия прямоугольника, где N=2704,676,169.
- Нет отдельного objectness. Берём максимум 80 оценок класса.
- На каждую из четырёх сторон предсказываются 8 логитов z_k, k=0…7 (reg_max=7). Из логитов получаем вероятности stable softmax:
$$p_k=\frac{e^{z_k-\max z}}{\sum_{j=0}^{7} e^{z_j-\max z}}.$$
- Расстояние от опорной точки до соответствующей стороны — математическое ожидание:
$$d=s\sum_{k=0}^{7} k p_k.$$
- Опорная точка сетки: $p_x=g_xs+(s-1)/2$, $p_y=g_ys+(s-1)/2$.
- Прямоугольник: $(p_x-d_l,p_y-d_t,p_x+d_r,p_y+d_b)$. После этого общий отбор CAR, обратный letterbox и NMS.

### 5.5. Подавление не-максимумов (NMS)

Для двух прямоугольников A и B определим Intersection over Union:
$$\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}.$$

Площадь пересечения: ширина $\max(0,\min(x_{2A},x_{2B})-\max(x_{1A},x_{1B}))$, высота аналогично для y; перемножаем. В нашей реализации координаты непрерывные, ширина x2-x1 без +1. IoU лежит на [0,1].

Модель выдаёт несколько рамок вокруг одной машины. NMS сортирует кандидатов по confidence, оставляет максимальный, подавляет сильно перекрывающиеся более слабые кандидаты (IoU > nms) и повторяет до конца. cv2.dnn.NMSBoxes принимает формат (x,y,w,h); мы конвертируем угловые точки. Поскольку оставлен только один класс, обычного NMS достаточно. confidence и nms — разные пороги.

### 5.6. Метрики валидации

Строка mov03478_bboxes.txt:
```text
0 CAR 339 82 446 169
```
ID=0, класс CAR, верхний левый угол (339,82), нижний правый (446,169).

На каждом кадре сортируем предсказания по убыванию confidence. Для очередной рамки ищем ещё не сопоставленную GT-рамку с максимальным IoU. Если IoU >= 0.5 (по умолчанию), фиксируем TP и помечаем GT как использованную. Если совпадения нет — FP. Оставшиеся GT — FN. Один объект может дать только один TP: дубликат становится FP. На пустом кадре каждое предсказание является FP. BUS не добавляется в GT; если автобус ошибочно назван CAR, это FP при отсутствии подходящей аннотации CAR.

$$TPR=\frac{TP}{TP+FN},\qquad FDR=\frac{FP}{TP+FP}.$$
TPR — доля найденных эталонных машин (recall, полнота). FDR — доля ложных среди всех предсказанных машин, $FDR=1-precision$ при ненулевом знаменателе. TPR стремится к 1, FDR — к 0. Если знаменатель равен нулю, программа возвращает 0 и указывает счётчики; математически доля в этом случае не определена.

Сначала суммируем TP,FP,FN по кадрам, затем делим (micro-aggregation). Не усредняем проценты кадров. TN для детектирования не определяем: число возможных фоновых рамок не фиксировано. Порог --iou не влияет на предсказания, он только определяет, какие прогнозы правильные относительно GT.

## 6. Результаты экспериментов

### 6.1. Полная валидация

Оценка на полном предоставленном наборе из 3456 кадров (ID 0–3455; 19 324 размеченных объекта CAR). Для всех трёх моделей использованы одинаковые параметры: confidence=0.25, nms=0.45, IoU=0.5. Инференс — OpenCV DNN на CPU (OpenCV 4.11.0).

| Модель | Кадров | TP | FP | FN | TPR | FDR |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv5n | 3456 | 17720 | 3113 | 1604 | 91.70% | 14.94% |
| YOLOX-S | 3456 | 18260 | 3989 | 1064 | 94.49% | 17.93% |
| NanoDet-Plus | 3456 | 12293 | 3772 | 7031 | 63.62% | 23.48% |

Наибольший TPR получил YOLOX-S (94.49%); меньший FDR — YOLOv5n (14.94%).

Полные результаты сохранены в results:

- yolov5n_metrics.json и yolov5n_validate.csv;
- yolox_metrics.json и yolox_validate.csv;
- nanodet_metrics.json и nanodet_validate.csv.

### 6.2. Контрольная выборка

Каждый 50-й кадр (ID 0, 50, …, 3450), всего 70 кадров и 387 эталонных CAR. Пороги такие же, как при полной валидации.

| Модель | TP | FP | FN | TPR | FDR |
|---|---:|---:|---:|---:|---:|
| YOLOv5n | 353 | 59 | 34 | 91.21% | 14.32% |
| YOLOX-S | 364 | 79 | 23 | 94.06% | 17.83% |
| NanoDet-Plus | 237 | 73 | 150 | 61.24% | 23.55% |

Эти показатели относятся только к контрольной выборке; для итоговой оценки следует использовать таблицу 6.1.

### 6.3. Визуальные результаты

В examples и results находятся изображения с размеченными автомобилями и их достоверностями. В results/traffic.mp4 сохранены 100 обработанных кадров (640×480, 25 FPS, 4 секунды). Для воспроизведения см. команды раздела 3.2.

## 7. Источники моделей и форматов

- YOLOv5 v7.0: https://github.com/ultralytics/yolov5/releases/tag/v7.0 ; исходный ONNX: https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx
- YOLOX: https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox ; веса: https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
- NanoDet: https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet ; веса: https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx
- OpenCV DNN: https://docs.opencv.org/4.11.0/d6/d0f/group__dnn.html

Веса из публичных официальных релизов не изменялись. Соответствующие upstream-лицензии находятся в models/.
