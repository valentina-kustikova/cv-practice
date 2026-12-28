import json  
import logging  

from pathlib import Path  
from time import perf_counter 

import numpy as np  
from sklearn.metrics import (
    accuracy_score,  
    f1_score,  
    classification_report
)

from data_loader import LandmarksDataLoader  # Загрузчик путей к изображениям и их меток
from feature_cache import (
    get_descriptors,  # Общая функция получения признаков с учётом кэша
    get_extractor_kwargs,  # Проверка и получение настроек экстрактора
    CNN_METHODS,  # Названия методов на основе CNN
    DEFAULT_CNN_LAYERS  # Слои по умолчанию для каждой архитектуры
)
from extractors import FeatureExtractor  # Фабрика экстракторов признаков
from bag_of_words import BagOfWords  # Визуальный словарь и классификатор
from visualization import visualize_image_with_histogram  # Вывод фотографии и гистограммы
from utils import read_image  # Чтение изображения с диска

logger = logging.getLogger(__name__)  # Логгер текущего модуля (__name__ — его имя)

PROJECT_PATH = Path(__file__).resolve().parent  # Абсолютный путь к родительскойпапке pipelines.py

# Параметры по умолчанию
BEST_PARAMS = {
    "sift": {
        "vocab_size": 512,  # Количество визуальных слов
        "C": 10,  # Параметр регуляризации SVM
        "gamma": "scale"  # Автоматический расчёт gamma по разбросу признаков
    },
    "kaze": {
        "vocab_size": 512,
        "C": 10,
        "gamma": "scale"
    },
    "resnet18": {
        "vocab_size": 256,  # Базовое значение, для улучшенной модели передаём 512
        "C": 1,
        "gamma": "scale"
    },
    "mobilenet_v3_small": {
        "vocab_size": 256,
        "C": 10,
        "gamma": "scale"
    },

    "efficientnet_b0": {
        "vocab_size": 512,
        "C": 1,
        "gamma": "scale"
    }
}


# Обучение словаря и классификатора на всей выборке trainval
def run_train(
    dataset_path,  # Путь к датасету
    method,  # Метод извлечения признаков
    model_path=None,  # Куда сохранить модель (None — путь по умолчанию)
    vocab_size=None,  # Размер словаря, None — взять из BEST_PARAMS
    classifier_type="svm",  # Тип классификатора
    C=None,  # Параметр C для SVM
    gamma=None,  # Параметр gamma для RBF-ядра SVM
    max_features=400,  # Ограничение числа ключевых точек которые находит в одном изображении SIFT/KAZE
    max_side=800,  # Ограничение большей стороны изображения для SIFT/KAZE
    include_other=False,  # Нужно ли включать класс 00_Other
    full_image=False,  # Обрабатывать полный кадр без центральной обрезки
    layer=None,  # Имя модуля CNN; None — стандартный слой выбранной сети
    exponent=1.0,  # Степень для преобразования гистограмм (1 — без изменения)
    standardize=False  # Нужно ли применять StandardScaler (во время обучения запоминаются дисперсия и среднее по каждому столбцу - визуальному слову)
    # чтобы наиболее частые признаки не доминировали в классификации.
):




    # Приводим название метода к общему виду и проверяем настройки экстрактора.
    method = method.strip().lower()
    extractor_kwargs = get_extractor_kwargs(
        method, max_features, max_side, layer=layer, full_image=full_image
    )
    # Для CNN получаем уже выбранный слой, у SIFT и KAZE такого параметра нет.
    layer = extractor_kwargs.get("layer")
    # Подставляем значения по умолчанию только вместо None.
    vocab_size, C, gamma = _resolve_training_defaults(
        method, vocab_size, C, gamma
    )
    # Если путь не указан, формируем имя файла модели сами.
    model_path = _resolve_model_path(model_path, method, full_image, layer)

    # Собираем параметры обучения в словарь, чтобы передавать их вместе.
    options = {
        "vocab_size": vocab_size,
        "classifier_type": classifier_type,
        "C": C,
        "gamma": gamma,
        "exponent": exponent,
        "standardize": standardize
    }

    start = perf_counter()  # Начало отсчёта времени обучения
    # Получаем пары (путь, класс) и отдельный список классов в том же порядке.
    samples, labels = _load_labeled_samples(
        dataset_path, "trainval", include_other  # Для обучения берём всю выборку trainval
    )
    _log_training_settings(method, labels, full_image, layer, options)  # Выводим настройки перед началом обучения

    # Получаем дескрипторы из кэша или вычисляем их с выбранными настройками.
    descriptors_list = get_descriptors(
        samples=samples,
        method=method,
        cache_dir=PROJECT_PATH / "data" / "cache",
        max_features=max_features,
        max_side=max_side,
        layer=layer,
        full_image=full_image
    )


    # Распаковываем options в именованные аргументы и обучаем BoW.
    bow, train_accuracy = _fit_bow(descriptors_list, labels, **options)

    # Эти параметры понадобятся, чтобы при тестировании получить признаки тем же способом.
    extractor_config = {
        "method": method,  # Название метода
        **extractor_kwargs,  # Добавляем все пары ключ-значение из extractor_kwargs
        "include_other": include_other  # Запоминаем, включался ли класс Other
    }
    # Записываем конфигурации в объект bow и сохраняем модель.
    _save_training_model(
        bow, model_path, extractor_config, options, len(samples), train_accuracy
    )

    logger.info("Train accuracy: %.4f", train_accuracy)  # Точность на обучающей выборке
    logger.info("Model saved: %s", model_path)  # Путь сохранённой модели
    logger.info("Total training time: %.4f s", perf_counter() - start)  # Время от start до сохранения модели и вывода сообщений
    return bow  # Возвращаем обученный объект BagOfWords


# Тестирование готовой модели, здесь ничего не переобучаем.
def run_test(dataset_path, model_path):
    start = perf_counter()  # Начинаем отсчёт времени тестирования
    bow = BagOfWords.load(model_path)  # Загружаем словарь, классификатор и их настройки
    config = bow.extractor_config  # Берём сохранённые настройки экстрактора
    method = config["method"]  # Узнаём метод извлечения признаков

    # Загружаем тестовую выборку с тем же правилом включения Other, что при обучении.
    samples, labels = _load_labeled_samples(
        dataset_path, "test", config.get("include_other", False)  # Если ключа include_other нет, используем False
    )
    logger.info("Method: %s", method)  # Выводим метод
    logger.info("Test images: %d", len(samples))  # Количество тестовых изображений
    if method in CNN_METHODS:
        logger.info("CNN layer: %s", config.get("layer", DEFAULT_CNN_LAYERS[method]))
        logger.info("Full image: %s", config.get("full_image", False))

    # Получаем дескрипторы с настройками из обученной модели.
    descriptors_list = get_descriptors(
        samples=samples,  # Пары из тестовой выборки
        method=method,  # Метод из конфигурации
        cache_dir=PROJECT_PATH / "data" / "cache" / "test",  # Отдельная папка кэша для теста
        full_image=config.get("full_image", False),  # Если ключа нет, считаем режим стандартным
        layer=config.get("layer"),  # Для старых моделей без слоя берём стандартный слой их сети
        max_features=config.get("max_features", 400),  # Ограничение ключевых точек
        max_side=config.get("max_side", 800)  # Ограничение размера изображения
    )

    logger.info("Computing test histograms...")
    histograms = bow.transform(descriptors_list)  # Строим гистограммы по готовому словарю KMeans
    predictions = bow.predict(histograms)  # Классифицируем все тестовые изображения

    # Собираем данные для итогового отчёта.
    results = {
        "method": method,  # Метод извлечения признаков
        "model": str(model_path),  # Преобразуем Path в строку для JSON
        "test_images": len(samples),  # Размер тестовой выборки
        **_calculate_test_metrics(labels, predictions),  # Добавляем в словарь рассчитанные метрики
        "testing_time": perf_counter() - start  # Время до расчёта основных метрик включительно
    }
    _print_test_results(results, labels, predictions)  # Выводим общие результаты в консоль
    # Тот же отчёт по классам, но в виде словаря для сохранения в JSON.
    results["classification_report"] = classification_report(
        labels, predictions, zero_division=0, output_dict=True  # При делении на ноль ставим 0, output_dict возвращает словарь
    )
    # Отдельно оцениваем изображения из NNSUDataset и ExtDataset.
    results["source_metrics"] = _evaluate_sources(
        dataset_path, samples, labels, predictions
    )
    _save_test_results(results, model_path)  # Сохраняем полный отчёт в файл
    return results  # Возвращаем словарь результатов


# Распознавание одной фотографии. Кэш дескрипторов здесь не используется.
def run_predict(image_path, model_path, output_path=None, show=True):
    bow = BagOfWords.load(model_path)  # Загружаем готовую модель
    method, extractor = _create_prediction_extractor(bow)  # Восстанавливаем нужный экстрактор
    image = read_image(image_path)  # Читаем фотографию

    start = perf_counter()  # Засекаем время только перед обработкой изображения
    descriptors, histogram, prediction = _predict_image(bow, extractor, image)  # Получаем дескрипторы, гистограмму и название класса
    elapsed = perf_counter() - start  # Время извлечения признаков и классификации

    # Выводим результат и размерности массивов в консоль.
    _print_prediction_results(
        method, image_path, prediction, descriptors, histogram, elapsed
    )
    # Строим визуализацию: фотография, предсказанный класс и гистограмма.
    visualize_image_with_histogram(
        image=image,  # Исходное изображение
        histogram=histogram,  # Гистограмма до преобразования классификатором
        predicted_class=prediction,  # Результат предсказания
        output_path=output_path,  # Куда сохранить картинку
        show=show  # Открывать ли окно визуализации
    )
    if output_path is not None:  # Если передан путь для сохранения
        logger.info("Visualization saved: %s", output_path)  # Сообщаем, куда сохранили визуализацию

    return prediction  # Возвращаем название одного предсказанного класса


# Подстановка гиперпараметров, которые пользователь не указал.
def _resolve_training_defaults(method, vocab_size, C, gamma):
    params = BEST_PARAMS[method]  # Берём словарь параметров выбранного метода

    if vocab_size is None:  # Если размер словаря не передали
        vocab_size = params["vocab_size"]  # Берём ранее подобранное значение
    if C is None:  # Если C не передали
        C = params["C"]  # Берём C по умолчанию
    if gamma is None:  # Если gamma не передали
        gamma = params["gamma"]  # Берём gamma по умолчанию

    return vocab_size, C, gamma  # Возвращаем три значения в виде кортежа


# Определение пути, по которому будем сохранять модель.
def _resolve_model_path(model_path, method, full_image, layer):
    if model_path is not None:  # Если пользователь уже указал путь
        return model_path  # Оставляем его без изменений

    # Для новых слоёв добавляем их имя, чтобы не перезаписывать базовые модели.
    suffix = ""
    if full_image:
        suffix = f"_full_{layer}"
    elif method in CNN_METHODS:
        if method == "efficientnet_b0" or layer != DEFAULT_CNN_LAYERS[method]:
            suffix = f"_{layer}"

    return PROJECT_PATH / "models" / f"final_{method}{suffix}.joblib"


# Общая загрузка выборки и меток для train и test.
def _load_labeled_samples(dataset_path, split, include_other):
    loader = LandmarksDataLoader(  # Создаём загрузчик датасета
        dataset_path=dataset_path,  # Передаём путь к корневой папке датасета
        include_other=include_other  # Учитываем настройку класса Other
    )
    samples = loader.load(split)  # Читаем нужную часть датасета (trainval или test)
    labels = [label for _, label in samples]  # Из каждой пары берём только метку, путь нам здесь не нужен (_)
    return samples, labels  # Возвращаем пары и список меток, порядок совпадает


# Вывод настроек обучения, на сами вычисления не влияет.
def _log_training_settings(method, labels, full_image, layer, options):
    classifier_type = options["classifier_type"]  # Достаём тип классификатора из словаря

    logger.info("Method: %s", method)  # Выбранный метод
    logger.info("Training images: %d", len(labels))  # Число меток равно числу изображений
    logger.info("Classes: %d", len(set(labels)))  # set убирает повторы, получаем число разных классов
    logger.info("Vocabulary size: %d", options["vocab_size"])  # Размер визуального словаря
    logger.info("Classifier: %s", classifier_type)  # Тип классификатора
    logger.info("Full image: %s", full_image)  # Включён ли полный кадр
    logger.info("Histogram exponent: %s", options["exponent"])  # Показатель степени
    logger.info("Standardization: %s", options["standardize"])  # Используется ли стандартизация

    if method in CNN_METHODS:  # Выводим имя слоя для любой CNN
        logger.info("CNN layer: %s", layer)
    if classifier_type in ("svm", "linear_svm"):  # C используется в обоих вариантах SVM
        logger.info("C: %s", options["C"])
    if classifier_type == "svm":  # Gamma нужна только для SVM с RBF-ядром
        logger.info("Gamma: %s", options["gamma"])


# Само обучение Bag of Words: словарь, гистограммы, классификатор.
def _fit_bow(
    descriptors_list, labels, vocab_size, classifier_type,
    C, gamma, exponent, standardize
):
    bow = BagOfWords(  # Создаём ещё не обученный объект
        vocab_size=vocab_size,  # Количество кластеров (визуальных слов)
        max_descriptors_per_image=100,  # Не более 100 дескрипторов от изображения при обучении словаря
        random_state=42,  # Фиксируем случайность для воспроизводимости
        clustering_method="minibatch"  # Используем MiniBatchKMeans для построения словаря
    )

    # Сначала обучаем визуальный словарь.
    logger.info("Training vocabulary...")
    bow.fit_vocabulary(descriptors_list)  # Кластеризуем дескрипторы обучающих изображений
    logger.info("Vocabulary shape: %s", bow.kmeans.cluster_centers_.shape)  # Размер матрицы центров (число слов, длина дескриптора)

    # Теперь каждое изображение можно описать гистограммой визуальных слов.
    logger.info("Computing histograms...")
    histograms = bow.transform(descriptors_list) # Строим по одной нормированной гистограмме на изображение
    logger.info("Histograms shape: %s", histograms.shape)  # Размер матрицы (число изображений, размер словаря)

    # Обучаем классификатор на полученных гистограммах.
    logger.info("Training classifier...")
    bow.fit_classifier(
        histograms,  # Входные признаки классификатора
        labels,  # Истинные классы изображений
        classifier_type=classifier_type,  # Выбранный классификатор
        C=C,  # Параметр регуляризации SVM
        gamma=gamma,  # Параметр RBF-ядра
        exponent=exponent,  # Степенное преобразование гистограмм
        standardize=standardize  # Флаг применения StandardScaler по каждому столбцу-визуальному слову!!
    )

    predictions = bow.predict(histograms)  # Получаем ответы на обучающей выборке
    train_accuracy = accuracy_score(labels, predictions)  # Сравниваем ответы с истинными метками
    return bow, train_accuracy  # Возвращаем модель и её точность на trainval


# Записываем настройки обучения и сохраняем готовую модель.
def _save_training_model(
    bow, model_path, extractor_config, options, train_images, train_accuracy
):
    classifier_type = options["classifier_type"]  # Узнаём тип классификатора
    bow.extractor_config = extractor_config  # Настройки экстрактора для будущего predict/test
    # Сохраняем параметры обучения и его результат отдельно от настроек экстрактора.
    bow.training_config = {
        "classifier": classifier_type,  # Название классификатора
        "vocab_size": options["vocab_size"],  # Размер словаря
        "C": options["C"] if classifier_type in ("svm", "linear_svm") else None,  # C сохраняем для SVM, в остальных случаях None
        "gamma": options["gamma"] if classifier_type == "svm" else None,  # Gamma сохраняем только для SVM с RBF
        "exponent": options["exponent"],  # Показатель степени
        "standardize": options["standardize"],  # Флаг стандартизации
        "train_images": train_images,  # Число обучающих изображений
        "train_accuracy": float(train_accuracy)  # Обычный float вместо числового типа библиотеки
    }
    bow.save(model_path)  # Вызываем метод сохранения из bag_of_words.py


# Расчёт общих метрик на тестовой выборке.
def _calculate_test_metrics(labels, predictions):
    accuracy = accuracy_score(labels, predictions)  # Доля совпавших ответов
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)  # Среднее F1 по классам с одинаковым весом каждого класса
    correct = int(np.sum(np.asarray(labels) == predictions))  # Сравниваем массивы поэлементно, суммируем True и получаем целое число

    return {  # Возвращаем метрики в словаре, чтобы добавить их в отчёт
        "correct_predictions": correct,
        "test_accuracy": float(accuracy),  # Приводим к обычному float для JSON
        "test_macro_f1": float(macro_f1)
    }


# Вывод общих метрик и отчёта по классам в консоль.
def _print_test_results(results, labels, predictions):
    print("\n" + "=" * 70)  # Пустая строка и разделитель
    print("TEST RESULTS")
    print("=" * 70)
    print("Method:", results["method"])  # Метод, который использовался при тестировании
    print("Test images:", results["test_images"])  # Общее число фотографий
    print("Correct predictions:", results["correct_predictions"])  # Число верных ответов
    print(f"Test accuracy: {results['test_accuracy']:.4f}")  # :.4f — вывод до четырёх знаков после запятой
    print(f"Test Macro F1: {results['test_macro_f1']:.4f}")
    print(f"Testing time: {results['testing_time']:.4f} s")
    print("\nClassification report:")
    print(classification_report(labels, predictions, zero_division=0))  # Отчёт с precision, recall, F1 и числом объектов каждого класса


# Расчёт точности отдельно для каждого источника фотографий.
def _evaluate_sources(dataset_path, samples, labels, predictions):
    test_path = Path(dataset_path) / "test"  # Путь к папке test
    # Имя источника — первая папка после test в пути к изображению.
    source_names = np.array([
        image_path.relative_to(test_path).parts[0]  # relative_to убирает общий путь, parts[0] берёт первый компонент
        for image_path, _ in samples  # Проходим по всем парам, метку здесь не используем
    ])
    true_labels = np.asarray(labels)  # Переводим список меток в массив NumPy для фильтрации маской
    source_metrics = {}  # Сюда будем складывать метрики по источникам

    print("\nRESULTS BY SOURCE")
    for source in sorted(set(source_names)):  # Убираем повторяющиеся имена и сортируем источники
        mask = source_names == source  # Массив True/False: относится ли изображение к текущему источнику
        source_accuracy = accuracy_score(true_labels[mask], predictions[mask])  # По маске берём только метки и ответы нужного источника
        source_correct = int(np.sum(true_labels[mask] == predictions[mask]))  # Считаем число правильных ответов в этой части выборки

        # Для каждого источника сохраняем свои результаты.
        source_metrics[source] = {
            "images": int(mask.sum()),  # Сумма True в маске — число фотографий этого источника
            "correct_predictions": source_correct,  # Количество верных ответов
            "accuracy": float(source_accuracy)  # Точность по этому источнику
        }
        # Выводим название источника, число верных ответов из общего и точность.
        print(
            f"{source}: "
            f"{source_correct}/{mask.sum()} | "
            f"accuracy={source_accuracy:.4f}"
        )

    return source_metrics  # Возвращаем словарь метрик по всем источникам


# Сохранение отчёта о тестировании в JSON.
def _save_test_results(results, model_path):
    results_path = (
        PROJECT_PATH / "results" / f"test_{Path(model_path).stem}.json"  # stem берёт имя файла модели без расширения .joblib
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)  # Создаём папку results, если её ещё нет

    with results_path.open("w", encoding="utf-8") as file:  # Открываем файл на запись, with закроет его автоматически
        json.dump(results, file, indent=4, ensure_ascii=False)  # Отступы 4 пробела; кириллица сохраняется без экранирования

    logger.info("Test results saved: %s", results_path)  # Выводим путь к сохранённому отчёту


# Восстанавливаем экстрактор для классификации одной фотографии.
def _create_prediction_extractor(bow):
    config = bow.extractor_config.copy()  # Копируем настройки, чтобы не менять исходный словарь модели
    method = config.pop("method")  # pop возвращает значение method и удаляет этот ключ из копии
    config.pop("include_other", None)  # Other относится к датасету, а не экстрактору; None — если ключа нет

    if method in CNN_METHODS:  # Для методов на основе CNN
        import torch  # Импортируем PyTorch только в этой ветке
        torch.set_num_threads(2)  # Ограничиваем число потоков CPU для операций PyTorch

    extractor = FeatureExtractor.create(method, **config)  # Фабрика создаёт нужный экстрактор; **config распаковывает его параметры
    if method in CNN_METHODS:
        logger.info("CNN layer: %s", config.get("layer", DEFAULT_CNN_LAYERS[method]))
        logger.info("Full image: %s", config.get("full_image", False))
    return method, extractor  # Возвращаем название метода и сам экстрактор


# Обработка одного изображения готовой моделью.
def _predict_image(bow, extractor, image):
    _, descriptors = extractor.detect_and_compute(image)  # Извлекаем дескрипторы, первый результат (ключевые точки) не нужен

    if len(descriptors) == 0:  # Если дескрипторы не найдены
        raise ValueError("No descriptors found in the image")  # Прерываем предсказание: классифицировать здесь нечего

    histogram = bow.compute_histogram(descriptors)  # Сопоставляем дескрипторы со словами и строим гистограмму
    prediction = bow.predict(histogram.reshape(1, -1))[0]  # reshape делает из вектора матрицу с одной строкой, [0] берёт один класс
    return descriptors, histogram, prediction  # Возвращаем данные для вывода и визуализации результата


# Вывод результата классификации одной фотографии.
def _print_prediction_results(
    method, image_path, prediction, descriptors, histogram, elapsed
):
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print("Method:", method)  # Название метода
    print("Image:", image_path)  # Путь к фотографии
    print("Predicted class:", prediction)  # Предсказанный класс
    print("Descriptors shape:", descriptors.shape)  # Число дескрипторов и длина каждого из них
    print("Histogram shape:", histogram.shape)  # Размер гистограммы (для итоговой модели 512)
    print("Histogram sum:", histogram.sum())  # После L1-нормализации сумма частот равна 1
    print(f"Prediction time: {elapsed:.4f} s")  # Время непосредственно обработки изображения, без загрузки модели


def run_inspect(
    method: str,
    layer: str,
    image_path: str | Path,
    full_image: bool = False
):
    from extractors import FeatureExtractor
    from utils import read_image

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    extractor = FeatureExtractor.create(
        method,
        device="cpu",
        layer=layer,
        full_image=full_image
    )

    image = read_image(image_path)

    _, descriptors = extractor.detect_and_compute(image)

    print("\n" + "=" * 50)
    print("FEATURE EXTRACTION RESULTS")
    print("=" * 50)

    print(f"Method: {method}")
    print(f"Image: {image_path}")
    print(f"Selected layer: {extractor.layer}")
    print(f"Descriptor size: {extractor.descriptor_size}")
    print(f"Descriptors shape: {descriptors.shape}")
    print(f"Number of descriptors: {len(descriptors)}")