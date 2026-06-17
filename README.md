# House Prices

Предсказание стоимости недвижимости по характеристикам дома.  
Датасет: [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

**Метрика:** RMSE на логарифмированном таргете (эквивалентно RMSLE).

---

## Структура проекта
```
final_project_house_price/
│
├─ 📄 main.py                # Точка входа. Запускает весь пайплайн обучения.
├─ 📄 config.py              # Централизованная конфигурация (пути, модели, параметры CV).
├─ 📄 data.py                # Загрузка train.csv и test.csv, разделение на X и y.
├─ 📄 features.py            # Конструирование признаков (TotalSF, RemodAge, GarageAge и др.).
├─ 📄 preprocessing.py       # Обработка пропусков, кодирование категориальных признаков.
├─ 📄 models.py              # Фабрика моделей. Инициализация алгоритмов (LightGBM, Ridge и др.).
├─ 📄 evaluate.py            # Логика кросс-валидации (KFold / StratifiedKFold).
├─ 📄 tuning.py              # Подбор гиперпараметров (Optuna).
├─ 📄 training.py            # Оркестратор: скрининг, тюнинг, финальное обучение.
├─ 📓 EDA.ipynb              # Jupyter Notebook с разведочным анализом данных.
│
├─ 📂 datas/                 # Директория для исходных данных (train.csv, test.csv).
└─ 📂 output/                # Директория для результатов (создается автоматически).
    ├─ 📂 metrics/           # Метрики кросс-валидации.
    ├─ 📂 models/            # Сохраненные веса лучших моделей.
    └─ 📂 submissions/       # Файлы submission.csv для Kaggle.
```
## Установка и запуск
* git clone <url-твоего-репозитория>
* cd final_project_house_price
* python -m venv .venv
* source .venv/bin/activate  # Для Windows: .venv\Scripts\activate

### Установка зависимостей
* pip install -r requirements.txt

### Подготовка данных

* Скачайте файлы train.csv и test.csv со страницы соревнования на Kaggle и поместите их в папку datas/.

### Запуск пайплайна
* python main.py

## Результат работы 

| № | Модель          | CV RMSE (среднее) | CV RMSE (std) |
|:--:|:---------------|------------------:|---------------:|
| 1  | stacking        | 0.108347          | 0.008088       |
| 2  | catboost        | 0.112616          | 0.008702       |
| 3  | lasso           | 0.113355          | 0.007795       |
| 4  | ridge           | 0.113356          | 0.007825       |
| 5  | elasticnet      | 0.113453          | 0.007723       |
| 6  | xgboost         | 0.114947          | 0.005333       |
| 7  | lightgbm        | 0.118488          | 0.006372       |
| 8  | neuralnet       | 0.313942          | 0.041571       |
| 9  | dummy_median    | 0.399940          | 0.016799       |