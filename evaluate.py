import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score


def rmse_cv(model, X, y, n_folds: int = 5, random_state: int = 42) -> np.ndarray:
    """
    Вычисляет метрику RMSE (Root Mean Squared Error) для каждого фолда кросс-валидации.

    sklearn's cross_val_score возвращает отрицательный MSE (neg_mean_squared_error),
    поэтому мы берем модуль (меняем знак) и извлекаем квадратный корень для получения RMSE.

    Args:
        model: Объект модели scikit-learn.
        X (pd.DataFrame или np.ndarray): Матрица признаков.
        y (pd.Series или np.ndarray): Целевая переменная.
        n_folds (int): Количество фолдов для кросс-валидации.
        random_state (int): Сид для фиксирования случайного состояния (воспроизводимость).

    Returns:
        np.ndarray: Массив значений RMSE для каждого фолда.
    """
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scores = np.sqrt(
        -cross_val_score(model, X, y, scoring="neg_mean_squared_error", cv=cv)
    )
    return scores


def evaluate_models(models: dict, X, y, n_folds: int = 5, random_state: int = 42) -> pd.DataFrame:
    """
    Запускает кросс-валидацию для каждой модели из реестра и возвращает
    отсортированную таблицу сравнения результатов.

    Результаты сортируются по возрастанию среднего RMSE (cv_rmse_mean) —
    лучшая модель находится по индексу 0.

    Args:
        models (dict): Словарь с моделями в формате {имя_модели: объект_модели}.
        X (pd.DataFrame или np.ndarray): Матрица признаков.
        y (pd.Series или np.ndarray): Целевая переменная.
        n_folds (int): Количество фолдов для кросс-валидации.
        random_state (int): Сид для фиксирования случайного состояния.

    Returns:
        pd.DataFrame: Таблица с колонками ['model_name', 'cv_rmse_mean', 'cv_rmse_std'],
                      отсортированная по лучшему (минимальному) RMSE.
    """
    results = []
    for model_name, model in models.items():
        scores = rmse_cv(model=model, X=X, y=y, n_folds=n_folds, random_state=random_state)
        results.append({
            "model_name": model_name,
            "cv_rmse_mean": scores.mean(),
            "cv_rmse_std": scores.std(),
        })

    return pd.DataFrame(results).sort_values("cv_rmse_mean").reset_index(drop=True)