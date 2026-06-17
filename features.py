import numpy as np
import pandas as pd



# ---------------------------------------------------------------------------
# Фильтрация выбросов
# ---------------------------------------------------------------------------

def remove_outliers(X: pd.DataFrame, y: pd.Series, area_thresh: float = 4000, price_thresh: float = 300000) -> tuple:
    """
    Удаляет выбросы GrLivArea vs SalePrice.

    Args:
        X (pd.DataFrame): Исходный датасет,
        y (pd.Series): Таргет,
        area_thresh(float): Граница по площади
        price_thresh(float): Граница по цене

    Returns:
        Кортеж без выбросов (X, y)
    
    """
    if {'GrLivArea'}.issubset(X.columns):
        condition = (X["GrLivArea"] > area_thresh) & (y < price_thresh)
        return X.loc[~condition].copy(), y.loc[~condition].copy()
    
    return X.copy(), y.copy()


# ---------------------------------------------------------------------------
# Трансформация таргета
# ---------------------------------------------------------------------------

def transform_target(y: pd.Series, use_log: bool = True) -> pd.Series:
    """
    Применяем log1p к таргету чтобы сделать его распределение ближе к нормальному.
    log1p(x) = log(1 + x), безопасно когда х=0.
    """
    if use_log:
        return np.log1p(y)
    return y


def inverse_transform_target(y_pred, use_log: bool = True):
    """Обратное преобразование для log1p: expm1(x) = exp(x) - 1."""
    if use_log:
        return np.expm1(y_pred)
    return y_pred


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создает новые производные признаки на основе существующих.
   
    Args:
        df (pd.DataFrame): Исходный датасет.

    Returns:
        pd.DataFrame: Датасет с добавленными новыми признаками.
    """
    df = df.copy()
    #-----------------------
    #Признаки площадей
    #-----------------------
        
    # Общая площадь дома (надземная + подвал + гараж) - полезная 
    total_sf_cols = ['TotalBsmtSF', 'GrLivArea', 'GarageArea']
    if all(col in df.columns for col in total_sf_cols):
        df['TotalSF'] = df['TotalBsmtSF'] + df['GrLivArea'] + df['GarageArea']
    
    # Жилая площадь на комнату - показатель просторности    
    liv_room_cols = ['GrLivArea','TotRmsAbvGrd']
    if all(col in df.columns for col in liv_room_cols):
        df['LivAreaPerRoom'] = df['GrLivArea'] / (df['TotRmsAbvGrd'] + 1) # +1 чтобы избежать деления на 0
   
    # Площадь гаража на машину (показатель "размерности гаража")
    garage_area_cols = ['GarageArea', 'GarageCars']
    if all(col in df.columns for col in garage_area_cols):
        df['GarageAreaPerCar'] = df['GarageArea'] / (df['GarageCars'] + 1)
    
    #----------------------------
    #Признаки возраста и времени
    #----------------------------
    house_age_cols = ['YrSold', 'YearBuilt']    
    # Возраст дома на момент продажи
    if all(col in df.columns for col in house_age_cols):
        df['HouseAge'] = df['YrSold'] - df['YearBuilt']

    # Возраст после последней реконструкци
    remod_age_cols = ['YrSold', 'YearRemodAdd']
    if all(col in df.columns for col in remod_age_cols):
        df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']

    # Возраст гаража
    garage_age_cols = ['YrSold', 'GarageYrBlt']
    if all(col in df.columns for col in garage_age_cols):
        df['GarageAge'] = df['YrSold'] - df['GarageYrBlt']

    return df