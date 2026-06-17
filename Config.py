from pathlib import Path
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).parent.resolve()

config_dict = {
    'paths': {
        'path_to_train': str(PROJECT_ROOT / 'datas' / 'train.csv'),
        'path_to_test':  str(PROJECT_ROOT / 'datas' / 'test.csv'),
        'output_dir':    str(PROJECT_ROOT / 'output'),
    },
    'columns': {
        'target_col': 'SalePrice',
        'id_col': 'Id'
    },
    'cross_val_param': {
        'n_folds': 5,
        'random_state': 42  # Единая точка контроля случайности
    },
    'choose_model': {
        'baseline_model': 'dummy_median',
        'main_model_name': 'lightgbm',
        'use_best_cv_model_for_final_fit': True
    },
    'flags': {
        'save_metrics': True,
        'save_model': True,
        'save_submission': True,
        'remove_outliers': True,
        'use_log_target': True
    },
    'model_params':{
        'ridge': {'alpha': 10.0},
        'lasso': {'alpha': 1e-4, 'max_iter': 10000},
        'elasticnet': {'alpha': 1e-4, 'l1_ratio': 0.7, 'max_iter': 10000},
        'lightgbm': {'objective': 'regression','n_estimators': 1000,
                     'learning_rate': 0.01, 'num_leaves': 16, 'max_depth': 4,
                     'random_state': 42, 'min_child_samples': 20, 'subsample': 0.7,
                     'colsample_bytree': 0.7, 'reg_alpha': 0.1, 'reg_lambda': 0.1,
                     'n_jobs': -1, 'verbose': -1 
            },
        'xgboost': {'objective': 'reg:squarederror', 'n_estimators': 10000, 'learning_rate': 0.01,
                    'max_depth': 4, 'random_state': 42, 'subsample': 0.7,
                     'colsample_bytree': 0.7, 'reg_alpha': 0.1, 'reg_lambda': 0.1,
                     'n_jobs': -1, 'verbosity': 0, 'eval_metric': 'rmse' 
            },
        'catboost': {'iterations': 1000, 'learning_rate': 0.05, 'depth': 6,
                     'random_state': 42, 'l2_leaf_reg': 3, 'verbose': 500
            },
        'neuralnet': {
            'hidden_dims': (256, 128, 64), 'dropout': 0.2, 'lr': 0.001,
            'epochs': 1000, 'batch_size': 64, 'patience': 50, 'val_fraction': 0.2
        }
    },
        # СЕКЦИИ ДЛЯ OPTUNA
    'tuning': {
        'enabled': False,          # Переключатель: True - тюним, False - берем дефолтные из 'models'
        'n_trials': 20,           # Количество попыток (для начала хватит 20-30)
        'timeout': 300,           # Максимальное время на тюнинг одной модели в секундах (опционально)
        'models_to_tune': ['xgboost', 'lightgbm','catboost'] # Какие модели будем улучшать
    },
    'search_spaces': {
        'xgboost': {
            'n_estimators': {'type': 'int', 'low': 1000, 'high': 10000, 'step': 1000},
            'max_depth': {'type': 'int', 'low': 3, 'high': 8},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high': 0.3, 'log': True},
            'reg_alpha': {'type': 'float', 'low': 0.1, 'high': 0.5},
            'reg_lambda': {'type': 'float', 'low': 0.1, 'high': 0.5}
        },
        'catboost':{
            'iterations':{'type': 'int', 'low': 1000, 'high': 5000, 'step': 1000},
            'depth': {'type': 'int', 'low': 3, 'high': 8},
            'learning_rate': {'type': 'float', 'low': 0.01, 'high':0.3, 'log': True}
        },
        'lightgbm': {
            'n_estimators': {'type': 'int', 'low': 1000, 'high': 10000, 'step': 1000},
            'max_depth': {'type': 'int', 'low': 3, 'high': 8},
            'min_child_samples': {'type': 'int', 'low': 10, 'high': 30},
            'num_leaves': {'type': 'int', 'low': 8, 'high': 128},
            'reg_alpha': {'type': 'float', 'low': 0.1, 'high': 0.5},
            'reg_lambda': {'type': 'float', 'low': 0.1, 'high': 0.5}
        }
    }
    
}

config = OmegaConf.create(config_dict)

_out = Path(config.paths.output_dir)
config.paths.metrics_dir = str(_out / 'metrics')
config.paths.models_dir = str(_out / 'models')
config.paths.submissions_dir = str(_out / 'submissions')