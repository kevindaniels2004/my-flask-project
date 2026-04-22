import numpy as np


def generate_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Create a simple housing-price style dataset."""
    sizes = np.array([600, 750, 900, 1100, 1250, 1400, 1600, 1800], dtype=float)
    prices = np.array([120, 150, 180, 220, 250, 280, 320, 360], dtype=float)
    return sizes, prices


def normalize_feature(feature: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = feature.mean()
    std = feature.std()
    normalized = (feature - mean) / std
    return normalized, mean, std


def predict(x: np.ndarray, weight: float, bias: float) -> np.ndarray:
    return weight * x + bias


def compute_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true - y_pred) ** 2)


def gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.1,
    iterations: int = 200,
) -> tuple[float, float, list[float]]:
    weight = 0.0
    bias = 0.0
    losses: list[float] = []
    n = len(x)

    for _ in range(iterations):
        y_pred = predict(x, weight, bias)
        error = y_pred - y

        dw = (2 / n) * np.sum(error * x)
        db = (2 / n) * np.sum(error)

        weight -= learning_rate * dw
        bias -= learning_rate * db
        losses.append(compute_loss(y, y_pred))

    return weight, bias, losses


def run_training(sample_size: float = 1500.0) -> dict:
    x_raw, y = generate_dataset()
    x, mean, std = normalize_feature(x_raw)
    weight, bias, losses = gradient_descent(x, y, learning_rate=0.1, iterations=200)

    normalized_sample = (sample_size - mean) / std
    predicted_price = predict(np.array([normalized_sample]), weight, bias)[0]

    points = [
        {"size": int(size), "price": int(price)}
        for size, price in zip(x_raw.tolist(), y.tolist())
    ]

    return {
        "dataset": points,
        "weight": float(weight),
        "bias": float(bias),
        "initial_loss": float(losses[0]),
        "final_loss": float(losses[-1]),
        "losses": [float(loss) for loss in losses],
        "sample_size": float(sample_size),
        "predicted_price": float(predicted_price),
    }
