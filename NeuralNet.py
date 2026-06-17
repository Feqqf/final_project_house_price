import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Проверка доступных устройств для обучения cpu/gpu/mps
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ---------------------------------------------------------------------------
# Архитектура сети
# ---------------------------------------------------------------------------

class MLPNet(nn.Module):
    """Многослойный перцептрон для регрессии.

    Каждый скрытый слой: Linear → BatchNorm1d → ReLU → Dropout.
    Выходной слой: Linear(hidden → 1), без активации.
    """

    def __init__(self, input_dim: int, hidden_dims: tuple, dropout: float):
        super().__init__()

        layers = []
        in_dim = input_dim

        # Строим скрытые слои последовательно
        for out_dim in hidden_dims:
            layers += [
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),  # стабилизирует обучение, ускоряет сходимость
                nn.ReLU(),
                nn.Dropout(dropout),      # случайно обнуляем нейроны — защита от переобучения
            ]
            in_dim = out_dim

        # Финальный слой: одно число на выходе (предсказание цены)
        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # squeeze убирает лишнее измерение: [batch, 1] → [batch]
        return self.net(x).squeeze(1)


# ---------------------------------------------------------------------------
# Sklearn-совместимая обёртка
# ---------------------------------------------------------------------------

class NeuralNetRegressor(BaseEstimator, RegressorMixin):
    """Обёртка над MLPNet с интерфейсом sklearn (fit / predict).

    Благодаря BaseEstimator и RegressorMixin эту модель можно передавать
    в cross_val_score, StackingRegressor и любые sklearn-утилиты.
    """

    def __init__(
        self,
        hidden_dims: tuple = (256, 128, 64),
        dropout: float = 0.3,
        lr: float = 1e-3,
        epochs: int = 500,
        batch_size: int = 128,
        patience: int = 30,
        val_fraction: float = 0.2,
        random_state: int = 42
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = get_device()
        self.random_state = random_state

    def fit(self, X, y):
        # --- Воспроизводимость ---
        # Фиксируем все генераторы случайных чисел
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        dev = torch.device(self.device)

        # --- Нормализация входных данных ---
        # Приводим все признаки к среднему=0, std=1.
        # Без этого нейросеть обучается медленно и нестабильно.
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        # --- Разбивка на train / val ---
        # val используется только для отслеживания переобучения и early stopping,
        # а не для оценки модели — кросс-валидация происходит снаружи (evaluate_models).
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, np.array(y),
            test_size=self.val_fraction,
            random_state=self.random_state,
        )

        # Переводим данные в тензоры PyTorch
        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=dev)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=dev)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=dev)
        y_val_t = torch.tensor(y_val, dtype=torch.float32, device=dev)

        # --- Создание модели ---
        input_dim = X_tr_t.shape[1]
        self.model_ = MLPNet(input_dim, self.hidden_dims, self.dropout).to(dev)

        # --- Оптимизатор и планировщик ---
        # Adam адаптивно меняет lr для каждого параметра.
        # ReduceLROnPlateau снижает lr в 2 раза, если val RMSE не улучшается 10 эпох.
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )
        loss_fn = nn.MSELoss()

        # --- Early stopping ---
        # Сохраняем лучшие веса и останавливаемся, если нет улучшений patience эпох.
        best_val_rmse = float("inf")
        best_weights = None
        epochs_no_improve = 0

        # --- Цикл обучения ---
        dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        for _ in range(self.epochs):
            # model.train() включает Dropout и BatchNorm в режим обучения
            self.model_.train()
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                preds = self.model_(X_batch)
                loss = loss_fn(preds, y_batch)
                loss.backward()   # вычисляем градиенты
                optimizer.step()  # обновляем веса

            # model.eval() выключает Dropout — предсказания становятся детерминированными
            self.model_.eval()
            with torch.no_grad():
                val_preds = self.model_(X_val_t)
                val_rmse = torch.sqrt(loss_fn(val_preds, y_val_t)).item()

            scheduler.step(val_rmse)

            # Проверяем улучшение и сохраняем лучшие веса
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_weights = copy.deepcopy(self.model_.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break  # останавливаемся раньше, если модель не улучшается

        # Восстанавливаем веса лучшей эпохи
        self.model_.load_state_dict(best_weights)
        return self

    def predict(self, X) -> np.ndarray:
        # --- Инференс ---
        # Применяем тот же scaler, что при обучении, и отключаем градиенты.
        dev = torch.device(self.device)
        X_scaled = self.scaler_.transform(X)
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=dev)

        self.model_.eval()
        with torch.no_grad():
            preds = self.model_(X_t)

        return preds.cpu().numpy()

# ---------------------------------------------------------------------------
# Создание нейронной сети
# ---------------------------------------------------------------------------

def neuralnet_mod(config) -> NeuralNetRegressor:
    """Создаёт NeuralNetRegressor с параметрами из Config."""
    params=config.model_params.neuralnet
    return NeuralNetRegressor(
        **params,
        random_state=config.cross_val_param.random_state
    )