# Практическая работа №1. Обработка изображений с использованием библиотеки OpenCV

## Цель работы

Цель работы - реализовать библиотеку простых фильтров для обработки изображений на Python с использованием OpenCV и NumPy. Фильтры выполняются через базовые матричные операции над массивами изображения.

## Структура проекта

```text
GusevDA/
└── 1_ImageProcessing/
    ├── input/
    │   └── 02_woman_face.png
    ├── output/
    │   ├── resize.png
    │   ├── gray.png
    │   ├── antique.png
    │   ├── fade.png
    │   ├── film.png
    │   ├── matte.png
    │   ├── scratches.png
    │   └── neon.png
    ├── filters.py
    ├── main.py
    ├── environment.yml
    ├── requirements.txt
    └── README.md
```

## Полная подготовка Windows с нуля

Инструкция рассчитана на **Windows 10/11, 64-разрядный процессор Intel/AMD и доступ к интернету**. Python заранее не требуется. Папка работы должна быть скачана и распакована, а не открыта внутри ZIP-архива.

Все команды ниже предназначены для **обычной командной строки `cmd.exe`**. Нажмите `Win+R`, введите `cmd` и нажмите Enter. Если уже открыт PowerShell, сначала введите `cmd`, чтобы перейти в нужную оболочку. Выполняйте команды по одной и дожидайтесь завершения каждой; при ошибке сначала устраните её.

Выберите **один** способ подготовки:

- **Вариант А — Python и pip:** установка Python, создание `.venv`, установка библиотек из `requirements.txt`.
- **Вариант Б — Miniconda:** установка менеджера окружений и создание окружения с Python, pip, NumPy и OpenCV.

После выбранного варианта переходите к общему разделу «Запуск фильтров». Оба способа устанавливают всё необходимое для **первой** работы; зависимости второй и третьей описаны в их папках.

### Вариант А. Установка Python и pip без Conda

#### 1. Скачать и установить Python

Команды скачивают официальный установщик Python 3.13.17 для Windows x64 во временную папку и устанавливают Python для текущего пользователя. `pip` включён в установку. `/quiet` означает установку без вопросов, а `start /wait` заставляет командную строку дождаться её окончания. Отдельный Python Launcher (`py`) для этих команд не нужен.

```bat
curl.exe --fail --location "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe" --output "%TEMP%\python-3.13.17-amd64.exe"
start /wait "" "%TEMP%\python-3.13.17-amd64.exe" /quiet InstallAllUsers=0 Include_pip=1 Include_launcher=0 Include_test=0 PrependPath=1 TargetDir="%LOCALAPPDATA%\Programs\Python\Python313"
```

Проверить установленный интерпретатор и наличие pip:

```bat
"%LOCALAPPDATA%\Programs\Python\Python313\python.exe" --version
"%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m ensurepip --upgrade
"%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m pip --version
```

`ensurepip` устанавливает/восстанавливает встроенный pip, если он отсутствует. Здесь используется полный путь к Python: команды работают в том же окне, даже если обновлённый `PATH` ещё не подхватился. Отдельный `get-pip.py` скачивать не требуется.

#### 2. Перейти в папку первой работы

Для расположения проекта на данном компьютере команда полностью выглядит так:

```bat
cd /d "C:\Users\Dmitriy\cv-practice\GusevDA\1_ImageProcessing"
dir main.py filters.py requirements.txt input\02_woman_face.png
```

На другом компьютере замените **только путь внутри кавычек** на фактическую папку `1_ImageProcessing`. Её полный путь можно скопировать из адресной строки Проводника. `/d` позволяет одновременно сменить папку и диск. `dir` должен показать перечисленные файлы; если их нет, выбран неверный каталог.

#### 3. Создать окружение и установить библиотеки

```bat
"%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys, cv2, numpy as np; print('Python:', sys.executable); print('OpenCV:', cv2.__version__); print('NumPy:', np.__version__)"
```

`.venv` — локальное окружение этой работы: библиотеки устанавливаются в него. После активации приглашение обычно начинается с `(.venv)`, а проверка должна вывести путь с `1_ImageProcessing\.venv\Scripts\python.exe`. Использование `python -m pip` связывает установку пакетов с тем Python, которым затем запускается программа.

OpenCV устанавливается пакетом `opencv-python`, а импортируется как `cv2`; NumPy устанавливается пакетом `numpy`. `pip check` проверяет согласованность зависимостей, последняя команда — возможность импорта библиотек.

#### 4. Повторный запуск в новом окне cmd

Установку и создание `.venv` повторять не нужно. Достаточно перейти в папку, активировать окружение и запустить программу:

```bat
cd /d "C:\Users\Dmitriy\cv-practice\GusevDA\1_ImageProcessing"
call .venv\Scripts\activate.bat
python main.py --filter all --input "input\02_woman_face.png" --output "output"
```

На другом компьютере в `cd /d` указывается его фактическая папка. Окружение `.venv` создаётся там заново: копировать его с другого компьютера или публиковать в GitHub не нужно. Для выхода из активного окружения:

```bat
deactivate
```

### Вариант Б. Установка Miniconda, Python и библиотек

Этот вариант заменяет вариант А. Miniconda содержит Conda и базовый Python, а команда `conda create` устанавливает отдельный Python и библиотеки для работы. Полный дистрибутив Anaconda не требуется.

#### 1. Скачать и установить Miniconda

Выполните в `cmd.exe`:

```bat
curl.exe --fail --location "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe" --output "%TEMP%\miniconda-lab1.exe"
start /wait "" "%TEMP%\miniconda-lab1.exe" /InstallationType=JustMe /AddToPath=0 /RegisterPython=0 /S /D=%USERPROFILE%\miniconda3
call "%USERPROFILE%\miniconda3\Scripts\activate.bat"
conda --version
```

`/S` включает установку без вопросов. Параметр `/D=...` должен оставаться последним и, по правилам установщика Miniconda, задаётся без кавычек. Установка выполняется в папку текущего пользователя. `call ...activate.bat` подключает Conda в текущем окне без изменения системного `PATH` и без `conda init`.

Если Miniconda уже установлена, повторную установку пропустите и используйте её `Scripts\activate.bat` либо откройте «Anaconda Prompt» из меню «Пуск». В примерах предполагается указанное выше место установки.

#### 2. Создать и проверить окружение

```bat
conda create --name cv_practice --override-channels --channel conda-forge python=3.10 pip numpy opencv --yes
conda activate cv_practice
python --version
python -m pip --version
python -m pip check
python -c "import sys, cv2, numpy as np; print('Python:', sys.executable); print('OpenCV:', cv2.__version__); print('NumPy:', np.__version__)"
```

Указанные Python 3.10, NumPy и OpenCV соответствуют составу `environment.yml`; команда дополнительно явно устанавливает pip. `--override-channels --channel conda-forge` выбирает пакеты только из conda-forge. Здесь OpenCV устанавливается пакетом Conda `opencv`, который также предоставляет модуль `cv2`: повторно ставить `opencv-python` через pip в это окружение не требуется.

В приглашении должно появиться `(cv_practice)`. Если окружение с таким именем уже создано для этой работы, пропустите `conda create` и выполните `conda activate cv_practice`.

#### 3. Перейти к проекту и запустить

```bat
cd /d "C:\Users\Dmitriy\cv-practice\GusevDA\1_ImageProcessing"
dir main.py filters.py input\02_woman_face.png
python main.py --filter all --input "input\02_woman_face.png" --output "output"
```

На другом компьютере замените путь в `cd /d` на фактическую папку `1_ImageProcessing`.

#### 4. Повторный запуск в новом окне cmd

```bat
call "%USERPROFILE%\miniconda3\Scripts\activate.bat"
conda activate cv_practice
cd /d "C:\Users\Dmitriy\cv-practice\GusevDA\1_ImageProcessing"
python main.py --filter all --input "input\02_woman_face.png" --output "output"
```

Переустанавливать Miniconda или заново создавать окружение не нужно. Для выхода из окружения:

```bat
conda deactivate
```

## Запуск фильтров

Следующие команды одинаковы для обоих вариантов: выполните их **из папки `1_ImageProcessing` с активным окружением**. Исходное изображение `input\02_woman_face.png` уже входит в работу.

### Все восемь фильтров одной командой

```bat
python main.py --filter all --input "input\02_woman_face.png" --output "output"
```

Программа создаст папку `output`, если её ещё нет, и запишет восемь PNG. Каждый фильтр получает одно и то же исходное фото. При повторном запуске файлы с теми же именами перезаписываются. Обработка выполняется циклами Python по пикселям, поэтому большое фото может обрабатываться некоторое время без сообщений в консоли.

Открыть папку с результатами:

```bat
explorer.exe output
```

### Каждый фильтр отдельно

Для отдельного фильтра `--output` должен содержать **имя файла с расширением**, а папка назначения уже должна существовать. Следующая команда создаёт её при необходимости:

```bat
if not exist output mkdir output
```

Далее можно скопировать любую одну команду:

```bat
python main.py --filter resize --input "input\02_woman_face.png" --output "output\resize.png"
python main.py --filter gray --input "input\02_woman_face.png" --output "output\gray.png"
python main.py --filter antique --input "input\02_woman_face.png" --output "output\antique.png"
python main.py --filter fade --input "input\02_woman_face.png" --output "output\fade.png"
python main.py --filter film --input "input\02_woman_face.png" --output "output\film.png"
python main.py --filter matte --input "input\02_woman_face.png" --output "output\matte.png"
python main.py --filter scratches --input "input\02_woman_face.png" --output "output\scratches.png"
python main.py --filter neon --input "input\02_woman_face.png" --output "output\neon.png"
```

Сохранить повторную обработку в отдельную папку, сохранив предыдущие результаты:

```bat
python main.py --filter all --input "input\02_woman_face.png" --output "output_repeat"
```

У `scratches` новое расположение царапин и шум выбираются случайно. Остальные фильтры при одинаковом входе и неизменном коде дают тот же результат.

Посмотреть доступные аргументы:

```bat
python main.py --help
```

### Если команда не запускается

- **`python` не найден или открывается Microsoft Store:** в варианте А выполните `call .venv\Scripts\activate.bat` из папки работы; в варианте Б подключите Conda и выполните `conda activate cv_practice`.
- **Нет модуля `cv2` или `numpy`:** проверьте активное окружение командой `python -c "import sys; print(sys.executable)"`. В варианте А повторите `python -m pip install -r requirements.txt`; в варианте Б — `conda install --name cv_practice --override-channels --channel conda-forge numpy opencv --yes`.
- **Не найден `main.py` или исходное фото:** проверьте `cd /d` и `dir main.py input\02_woman_face.png`. Команды используют пути относительно текущей папки.
- **Не сохраняется отдельный фильтр:** сначала выполните `if not exist output mkdir output` и укажите имя вида `output\neon.png`, а не просто папку `output`.

Команды установки основаны на официальной документации: [установка Python из командной строки](https://docs.python.org/3.13/using/windows.html#installing-without-ui), [виртуальное окружение venv](https://docs.python.org/3.13/library/venv.html), [установка Miniconda на Windows](https://docs.conda.io/projects/conda/en/stable/user-guide/install/windows.html).

## Описание реализованных фильтров

### 1. Resize

Фильтр изменяет размер изображения без использования `cv2.resize()`. Для каждого пикселя нового изображения вычисляется соответствующая координата в старом изображении:

```text
x_old = int(x_new / scale)
y_old = int(y_new / scale)
```

После этого копируется один пиксель исходного изображения с округлением вычисленных координат вниз; усреднение соседей не выполняется.

### 2. GrayScale

Фильтр переводит цветное изображение в оттенки серого по формуле яркости:

```text
Gray = 0.114 * B + 0.587 * G + 0.299 * R
```

Полученная яркость записывается во все три канала B, G и R.

### 3. Antique

Фильтр создает эффект старой фотографии. Для этого применяется сепия-преобразование:

```text
R' = 0.393R + 0.769G + 0.189B
G' = 0.349R + 0.686G + 0.168B
B' = 0.272R + 0.534G + 0.131B
```

После вычисления значения ограничиваются диапазоном от 0 до 255.

### 4. Fade Color

Фильтр выцветания уменьшает насыщенность изображения. Сначала изображение смешивается с серой версией, затем немного осветляется:

```text
Result = Image * 0.5 + Gray * 0.3 + 255 * 0.2
```

Половина значения берётся из исходного канала, 30% — из серой версии, 20% — из белого цвета.

### 5. Film

Фильтр имитирует необычную пленку. Синий канал усиливается, зелёный немного ослабляется, а красный преобразуется с инверсией. Каналы между собой не смешиваются:

```text
B' = min(255, 1.2 * B)
G' = 0.9 * G
R' = 255 - 0.5 * R
```

### 6. Matte

Фильтр создает белую овальную рамку по краям фотографии. Для каждого пикселя вычисляется квадрат нормированного расстояния от центра:

```text
d = ((x - cx) / rx)^2 + ((y - cy) / ry)^2
```

Чем дальше пиксель от центра, тем сильнее он смешивается с белым цветом.

### 7. Scratches and Noise

Сначала применяется сепия (`antique_image`). Затем к каждому каналу прибавляется равномерный целочисленный шум от -25 до 25; результат ограничивается диапазоном 0–255. Поверх изображения рисуются 80 тонких царапин: каждая состоит из шести точек со случайными боковыми отклонениями. Поэтому линии имеют разную длину, наклон, изгиб и яркость.

В конце добавляется лёгкая чёрная виньетка. Для нормированного расстояния `d` из раздела Matte используется множитель `1 - 0.25 * min(1, d / 2)`: центр сохраняет яркость, углы затемняются примерно на 25%.

### 8. Neon

Фильтр выделяет контуры объектов и подсвечивает их. Сначала изображение переводится в серый цвет. Затем вычисляются простые градиенты по горизонтали и вертикали:

```text
Gx = I(x, y) - I(x + 1, y)
Gy = I(x, y) - I(x, y + 1)
difference = abs(Gx) + abs(Gy)
```

Если `difference > 20`, пиксель окрашивается в пурпурный цвет (BGR: `[255, 0, 255]`). Более низкий порог позволяет выделить больше деталей. Остальные внутренние пиксели затемняются до 25% исходной яркости. Размытие не применяется; крайняя рамка шириной один пиксель остаётся чёрной.

## Файлы программы

- `filters.py` - библиотека фильтров.
- `main.py` - скрипт запуска с аргументами командной строки.
- `input/` - папка с исходным изображением.
- `output/` - папка с результатами обработки.

## Простая структура кода

В файле `filters.py` каждый фильтр реализован отдельной функцией. В файле `main.py` выполняются четыре действия: разбираются аргументы командной строки, читается изображение, применяется выбранный фильтр и сохраняется результат.

## Список фильтров для запуска

```text
resize
gray
antique
fade
film
matte
scratches
neon
all
```
