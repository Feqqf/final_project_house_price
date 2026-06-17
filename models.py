from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import RobustScaler
from Config import config

from NeuralNet import neuralnet_mod



# ---------------------------------------------------------------------------
# Линейные модели
# Используем RobustScaler — он устойчив к выбросам,
# ---------------------------------------------------------------------------

def ridge_mod(config):
    params=config.model_params.ridge
    return Pipeline(
        steps=[
            ('scaler', RobustScaler()),
            ('ridge', Ridge(**params))
        ]
    )
    
def lasso_mod(config):
    params=config.model_params.lasso
    return Pipeline(
        steps=[
            ('scaler', RobustScaler()),
            ('lasso', Lasso(**params, random_state=config.cross_val_param.random_state))
        ]
    )
    
def elastic_mod(config):
    params=config.model_params.elasticnet
    return Pipeline(
        steps=[
            ('scaler', RobustScaler()),
            ('elasticnet', ElasticNet(**params, random_state=config.cross_val_param.random_state))
        ]
    )
    
# ---------------------------------------------------------------------------
# Градиентные бустинги
# ---------------------------------------------------------------------------

def lightgbm_mod(config):
    params=config.model_params.lightgbm
    return LGBMRegressor(**params)
    
def xgboost_mod(config):
    params=config.model_params.xgboost
    return XGBRegressor(**params)
    
def catboost_mod(config):
    params=config.model_params.catboost
    return CatBoostRegressor(**params)

# ---------------------------------------------------------------------------
# Стекинг-ансамбль
# Базовые модели предсказывают, мета-модель (Ridge) учится на их предсказаниях.
# passthrough=False: мета-модель видит только out-of-fold предсказания базовых моделей.
# ---------------------------------------------------------------------------

def stacking_mod(config):
    return StackingRegressor(
        estimators=[
            ("ridge", ridge_mod(config)),
            ("lasso", lasso_mod(config)),
            ("elasticnet", elastic_mod(config)),
            ("lgbm", lightgbm_mod(config)),
            ('xgb', xgboost_mod(config)),
            ('cat', catboost_mod(config))
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=config.cross_val_param.n_folds,
        n_jobs=-1,
        passthrough=False,
    )
    
def get_models(config) -> dict:
    """
    Возвращает словарь со всеми доступными для обучения моделями.
    Ключ - название модели, значение - инициализированный объект модели.
    
    """
    models = {
        "dummy_median": DummyRegressor(strategy="median"),  # baseline
        "ridge": ridge_mod(config),
        "lasso": lasso_mod(config),
        "elasticnet": elastic_mod(config),
        "lightgbm": lightgbm_mod(config),
        "xgboost": xgboost_mod(config),
        "catboost": catboost_mod(config),
        "stacking": stacking_mod(config),
        "neuralnet": neuralnet_mod(config)
    }
    return models

def get_model_by_name(model_name: str, config):
    """
    Получает объект модели по её имени.
    
    Args:
        model_name (str): Имя модели (ключ из словаря get_models).
        config: конфиг проекта.
        
    Returns:
        object: Инициализированный объект модели.
        
    """
    models = get_models(config)
    if model_name not in models:
        available = ", ".join(models.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")
    return models[model_name]
     
