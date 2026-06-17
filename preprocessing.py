import pandas as pd
import numpy as np
from features import add_basic_features



def drop_id_column(X_train: pd.DataFrame, X_test: pd.DataFrame, id_col: str):
    """Удаляет столбец с ID из тренировочной и тестовой выборок."""
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train.drop(columns=[id_col], errors='ignore', inplace=True)
    X_test.drop(columns=[id_col], errors='ignore', inplace=True)
    
    return X_train, X_test

def separate_features(df: pd.DataFrame) -> tuple:
    """
    Разделяет признаки на числовые и категориальные.
    
    Returns:
        tuple: (quantitative, qualitative) - списки имен числовых и категориальных признаков.
    """
    df = df.copy()
    quantitative = [f for f in df.columns if df.dtypes[f] != 'str'] #Численные признаки
    if 'SalePrice' in quantitative:
        quantitative.remove('SalePrice')
    qualitative = [f for f in df.columns if df.dtypes[f] == 'str'] #Категориальные признаки
    return quantitative, qualitative
    

def drop_columns(df: pd.DataFrame, qualitative: list) -> pd.DataFrame:
    """
    Получаем датасет и списки численных и категориальных признаков до энкодинга,
    и дропаем из датасета признаки которые были закодированы или малоинформативные 
    """
    # ---------------------------------
    # Признаки для дропа, из-за малого влияния или мультиколинеарности
    #----------------------------------
    df = df.copy()
    features_for_drop = ['GarageArea', 'GarageCars',
                     'TotRmsAbvGrd', 'YearBuilt',
                     'YearRemodAdd', 'MoSold',
                     'YrSold', 'MiscVal',
                     'BsmtFinSF2', 'LowQualFinSF',
                     '3SsnPorch', 'ScreenPorch'
                     ]
    
    
    # Важно: убедиться, что фичи были уже закодированы, а новые признаки созданы на основе старых, иначе возникнет ошибка   
    cols_to_drop = qualitative + features_for_drop
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    return df

def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Заполняет пропуски, опираясь на выбранную стратегию:
    - "None" — если объект отсутствует (нет гаража, подвала и т.д.)
    - 0 — числовая характеристика отсутствующего объекта
    - Мода — для редких пропусков в почти полных столбцах
    - Медиана по району — для LotFrontage
    """
    df = df.copy()

    # Отсутствие объекта (нет гаража, подвала и т.д.) — кодируем как "None"
    none_cols = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "MasVnrType"
    ]
    for col in none_cols:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    # Числовые характеристики отсутствующего объекта - 0
    zero_cols = [
        "GarageYrBlt", "GarageArea", "GarageCars",
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"
    ]
    for col in zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Редкие пропуски в почти полных столбцах заполняем модой
    mode_cols = [
        "MSZoning", "Electrical", "KitchenQual",
        "Exterior1st", "Exterior2nd", "SaleType", "Functional", "Utilities"
    ]
    for col in mode_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # LotFrontage коррелирует с районом — заполняем медианой по каждому отдельному району, и на всякий случай если
    # были районы с NaN, то заполняем медианой по всему признаку LotFrontage
    if "LotFrontage" in df.columns:
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda x: x.fillna(x.median())
        )
        df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    return df

def encode_categorical_features(df: pd.DataFrame, qualitative: list, target_col: str, mapping_dict: dict = None) -> tuple:
    """
    Кодирует категориальные признаки порядковым кодированием по целевой переменной (Target Encoding).
    Если передан mapping_dict, использует его (для тестовой выборки).
    
    Returns:
        tuple: (обновленный df, словарь маппинга)
    """
    df = df.copy()
    is_train = mapping_dict is None
    if is_train:
        mapping_dict = {}

    for q in qualitative:
        if q not in df.columns: continue
        
        if is_train:
            # Создаем маппинг ТОЛЬКО на этапе обучения
            ordering = df[[q, target_col]].groupby(q)[target_col].mean().sort_values().reset_index()
            ordering['ordering'] = range(1, len(ordering) + 1)
            mapping_dict[q] = dict(zip(ordering[q], ordering['ordering']))
            
        # Применяем маппинг (если категории нет в train, fillna(0) подставит нейтральный ранг)
        df[q + '_E'] = df[q].map(mapping_dict.get(q, {})).fillna(0).astype(int)
        
    return df, mapping_dict

def log_transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Применяет логарифмирование (log1p) к списку числовых признаков.
    """
    df = df.copy()
    
    skewed_cols = ['LotFrontage', 'LotArea', '1stFlrSF', 'GrLivArea', 'TotalBsmtSF', 'MasVnrArea', 'OpenPorchSF']
    for col in skewed_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    return df

def preprocess_features(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, id_col: str, target_col: str = 'SalePrice'):
    """
    Выполняет полный цикл предобработки данных.
    
    ВАЖНО: Аргумент y_train передается специально для корректного Target Encoding,
    чтобы избежать утечки целевой переменной (data leakage) из теста в трейн.
    
    Returns:
        tuple: (X_train_processed, X_test_processed)
    """
    # Удаляем ID
    X_train, X_test = drop_id_column(X_train, X_test, id_col=id_col)

    # Получим числовые и категориальные признаки (берем из train, чтобы избежать рассинхрона с test)
    _, qualitative = separate_features(X_train)
    
    # Заполним пропуски
    X_train = fill_missing_values(X_train)
    X_test = fill_missing_values(X_test)
    
    # Добавить новые признаки
    X_train = add_basic_features(X_train)
    X_test = add_basic_features(X_test)
    
    # Кодируем категориальные признаки
    # ВАЖНО: Для Target Encoding нам нужен y_train. Временно добавляем его в X_train.
    X_train_with_target = X_train.copy()
    X_train_with_target[target_col] = y_train
    
    # Обучаем маппер на train и кодируем train
    X_train_encoded, mapping_dict = encode_categorical_features(
        X_train_with_target, qualitative, target_col=target_col, mapping_dict=None
    )
    # Удаляем таргет из X_train после кодирования, чтобы он не попал в модель
    X_train_encoded = X_train_encoded.drop(columns=[target_col], errors='ignore')
    
    # Применяем тот же маппер к test (без target_col)
    X_test_encoded, _ = encode_categorical_features(
        X_test, qualitative, target_col=target_col, mapping_dict=mapping_dict
    )
    
    # Дропаем старые и ненужные признаки
    X_train_processed = drop_columns(X_train_encoded, qualitative)
    X_test_processed = drop_columns(X_test_encoded, qualitative)
    
    # Лог.трансформ для ассиметричных признаков
    X_train_processed = log_transform_features(X_train_processed)
    X_test_processed = log_transform_features(X_test_processed)
    
    # Выравнивание колонок (на случай, если в test появилась редкая категория, которая стала 0, или наоборот)
    X_train_processed, X_test_processed = X_train_processed.align(X_test_processed, join="left", axis=1, fill_value=0)
    
    return X_train_processed, X_test_processed
    