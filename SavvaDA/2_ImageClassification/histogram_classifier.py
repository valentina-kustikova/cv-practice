import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

def power_transform(
    histograms: np.ndarray,
    exponent: float = 1.0
) -> np.ndarray:

    return np.power(histograms, exponent)
# функция чтобы уменьшить влияние визуальных слов, которые встречаются очень часто
# и увеличить влияние редких визуальных слов
# степень от 0 до 1

def create_histogram_classifier(
    classifier_type: str,
    C: float,
    exponent: float = 1.0,
    standardize: bool = False,
    gamma: str | float = "scale",
    random_state: int = 42
) -> Pipeline:

    if C <= 0:
        raise ValueError("C must be positive")

    if not 0 < exponent <= 1:
        raise ValueError("Exponent must be in (0, 1]")


    if exponent == 1.0:
        power_step = "passthrough"  # пропускаем этот этап обработки
    else:
        power_step = FunctionTransformer(
            power_transform,
            kw_args={"exponent": exponent}
        )  # делаем обёртку над функцией

    if standardize:
        scaler_step = StandardScaler()
        # стандартизируем данные, чтобы они имели среднее 0 и стандартное отклонение 1
        # нужно чтобы SVM работал лучше, так как он чувствителен к масштабу признаков
        # не всегда улучшает качество
    else:
        scaler_step = "passthrough"

    if classifier_type == "linear_svm":

        classifier = LinearSVC(
            C=C,
            class_weight="balanced",
            dual=False,  # если объектов меньше чем слов словаря то двойственная задача оптимизации
            max_iter=10000,
            random_state=random_state  # при dual=False случайности здесь нет
        )

    elif classifier_type == "svm":

        classifier = SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            class_weight="balanced"
        )

    else:
        raise ValueError(
            f"Unknown classifier: {classifier_type}"
        )

    # pipeline последовательность которая выполняется как при обучении,
    # так и при предсказании

    return Pipeline([
        ("power", power_step),
        ("scaler", scaler_step),
        ("classifier", classifier)
    ])