# Лабораторная №3. Детектирование автомобилей

## Реализация

Программа обнаруживает автомобили на изображениях, в папке кадров и в видео. В `main.py` реализованы детекция (`image`, `sequence`), сохранение результатов с рамками и оценка по эталонной разметке (`validate`). Пример видео содержит первые 125 кадров исходного датасета.

## Алгоритмы

1. **Предобработка.** В `detector.py` кадр масштабируется с сохранением пропорций и дополняется серыми полями. Каналы переводятся из BGR в RGB, значения пикселей делятся на 255.
2. **Детекция.** OpenCV DNN загружает ONNX через `cv2.dnn.readNetFromONNX`. YOLO за один проход предсказывает координаты рамок и оценки классов. У YOLOv5n уверенность равна произведению оценки наличия объекта на оценку класса CAR. У YOLOv8n и YOLO11n используется оценка класса CAR.
3. **Постобработка.** Отобрать рамки класса CAR с уверенностью выше 0,25 и перевести координаты в систему исходного кадра. NMS с порогом IoU 0,45 подавляет дублирующие рамки.
4. **Оценка.** В `metrics.py` предсказания сопоставляются с эталонными рамками по убыванию уверенности. Совпадение засчитывается при IoU ≥ 0,5. IoU — отношение площади пересечения к площади объединения рамок. Каждый эталон используется один раз.

## Результаты

| Пример с YOLOv8n | Кадры | TP | FP | FN | TPR | FDR |
|---|---:|---:|---:|---:|---:|---:|
| Три снимка из `example/frames` | 3 | 15 | 0 | 0 | 1,0000 | 0,0000 |
| Ролик `example/traffic.mp4` | 125 | 552 | 29 | 0 | 1,0000 | 0,0499 |
| Полный датасет | 3 456 | 17 909 | 3 535 | 1 415 | 0,9268 | 0,1648 |

Сравнение моделей на одинаковой выборке из 72 кадров. Взят каждый 48-й кадр, начиная с нулевого.

| Модель | TP | FP | FN | TPR | FDR |
|---|---:|---:|---:|---:|---:|
| YOLOv5n | 373 | 70 | 27 | 0,9325 | 0,1580 |
| YOLOv8n | 376 | 76 | 24 | 0,9400 | 0,1681 |
| YOLO11n | 380 | 87 | 20 | 0,9500 | 0,1863 |

TP — верные детекции, FP — ложные детекции, FN — пропуски. TPR = TP / (TP + FN), FDR = FP / (TP + FP).

## Запуск

Выполнять в PowerShell из папки `3_ObjectDetection`. Веса, кадры, видео и разметка уже лежат в проекте.

```powershell
python -m pip install -r requirements.txt
```

### Фото и сравнение трёх моделей

```powershell
python main.py image --input example/frames/1.jpg --show
python main.py image --model all --input example/frames/1.jpg --show
```

### Просмотр и сохранение видео

```powershell
python main.py sequence --input example/traffic.mp4 --show
python main.py sequence --input example/traffic.mp4 --output results/detected.mp4
```

### Проверка метрик на кадрах и видео

```powershell
python main.py validate --input example/frames --annotations example/boxes.txt
python main.py validate --input example/traffic.mp4 --annotations example/traffic.txt
```

### Обработка папки кадров

```powershell
python main.py sequence --input example/frames --output results/frames
```

[Исходный датасет](https://cloud.unn.ru/s/bQedkcPmyMcKT63)