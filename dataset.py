from pathlib import Path
import torch


# Размер окна контекста
BLOCK_SIZE = 128

# Количество последовательностей в одном пакете
BATCH_SIZE = 64


def load_data():
    # Загружаем обучающую и валидационную последовательности
    train_data = torch.load(
        "data/train_ids.pt",
        map_location="cpu"
    )

    val_data = torch.load(
        "data/val_ids.pt",
        map_location="cpu"
    )

    return train_data, val_data


def get_batch(data, batch_size, block_size, device):
    # Максимальная допустимая начальная позиция
    max_start = len(data) - block_size

    # Случайно выбираем начальные позиции окон
    starts = torch.randint(
        0,
        max_start,
        (batch_size,)
    )

    # Создаём смещения внутри окна
    offsets = torch.arange(block_size)

    # Формируем входные последовательности X
    x = data[starts[:, None] + offsets]

    # Формируем целевые последовательности Y
    y = data[starts[:, None] + offsets + 1]

    # Переносим данные на выбранное устройство
    x = x.to(device)
    y = y.to(device)

    return x, y


if __name__ == "__main__":
    # Определяем устройство для вычислений
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Загружаем данные
    train_data, val_data = load_data()

    # Формируем один обучающий пакет
    x, y = get_batch(
        train_data,
        BATCH_SIZE,
        BLOCK_SIZE,
        device
    )

    print("Устройство:", device)

    print("\nРазмеры тензоров:")
    print("X:", x.shape)
    print("Y:", y.shape)

    print("\nПервый пример:")
    print("X:", x[0][:20].tolist())
    print("Y:", y[0][:20].tolist())

    # Проверяем сдвиг на один токен
    print("\nПроверка сдвига:")

    print(
        "X[0][1:] == Y[0][:-1]:",
        torch.equal(x[0][1:], y[0][:-1])
    )

    # Проверяем, что данные действительно находятся на нужном устройстве
    print("\nУстройство X:", x.device)
    print("Устройство Y:", y.device)
