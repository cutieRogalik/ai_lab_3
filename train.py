
import json
import math
import time
from pathlib import Path

import torch

from model import GPTLanguageModel
from dataset import (
    load_data,
    get_batch,
    BATCH_SIZE,
    BLOCK_SIZE
)


# Устройство для вычислений
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Количество эпох
EPOCHS = 10

# Скорость обучения
LEARNING_RATE = 3e-4

# Минимальная скорость обучения для Scheduler
MIN_LEARNING_RATE = 3e-5

# Weight Decay
WEIGHT_DECAY = 0.01

# Количество шагов оценки
EVAL_ITERS = 50

# Папки для сохранения результатов
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    was_training = model.training
    model.eval()

    results = {}

    for split_name, data in [
        ("train", train_data),
        ("val", val_data)
    ]:
        losses = torch.zeros(EVAL_ITERS)

        for i in range(EVAL_ITERS):
            x, y = get_batch(
                data,
                BATCH_SIZE,
                BLOCK_SIZE,
                device
            )

            logits, loss = model(x, y)

            losses[i] = loss.item()

        results[split_name] = losses.mean().item()

    # Возвращаем модель в прежний режим
    model.train(was_training)

    return results


def save_history(history):
    with open("training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


if __name__ == "__main__":

    # Загружаем данные
    train_data, val_data = load_data()

    # Создаём модель
    model = GPTLanguageModel().to(device)

    print("Устройство:", device)
    print("Размер обучающей выборки:", len(train_data))
    print("Размер валидационной выборки:", len(val_data))
    print("Количество параметров:", sum(
        p.numel() for p in model.parameters()
    ))

    # Создаём оптимизатор
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Scheduler: плавно уменьшаем Learning Rate
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=MIN_LEARNING_RATE
    )

    # История обучения
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_perplexity": [],
        "learning_rate": [],
        "epoch_time": []
    }

    # -----------------------------------------
    # INITIAL EVALUATION
    # -----------------------------------------

    results = estimate_loss(
        model,
        train_data,
        val_data
    )

    val_perplexity = math.exp(results["val"])

    print("\n--- Initial Evaluation ---")
    print(f"Train Loss: {results['train']:.4f}")
    print(f"Validation Loss: {results['val']:.4f}")
    print(f"Validation Perplexity: {val_perplexity:.2f}")

    # Сохраняем начальные метрики как epoch 0
    history["epoch"].append(0)
    history["train_loss"].append(results["train"])
    history["val_loss"].append(results["val"])
    history["val_perplexity"].append(val_perplexity)
    history["learning_rate"].append(LEARNING_RATE)
    history["epoch_time"].append(0)

    save_history(history)

    # Измерение использования VRAM
    if device.type == "cuda":
        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(device)

        vram_before = torch.cuda.memory_allocated(device)

    # -----------------------------------------
    # TRAINING
    # -----------------------------------------

    steps_per_epoch = len(train_data) // (BATCH_SIZE * BLOCK_SIZE)

    print("\n--- Training ---")
    print("Шагов на эпоху:", steps_per_epoch)

    total_start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        epoch_start_time = time.perf_counter()

        # Learning Rate, используемый в этой эпохе
        current_lr = optimizer.param_groups[0]["lr"]

        for step in range(steps_per_epoch):

            # Получаем Batch
            x, y = get_batch(
                train_data,
                BATCH_SIZE,
                BLOCK_SIZE,
                device
            )

            # Очищаем старые градиенты
            optimizer.zero_grad()

            # Forward Pass
            logits, loss = model(x, y)

            # Backward Pass
            loss.backward()

            # Обновляем параметры
            optimizer.step()

        # Оцениваем модель после эпохи
        results = estimate_loss(
            model,
            train_data,
            val_data
        )

        val_perplexity = math.exp(results["val"])

        # Обновляем Learning Rate для следующей эпохи
        scheduler.step()

        # Измеряем время эпохи
        if device == "cuda":
            torch.cuda.synchronize()

        epoch_time = time.perf_counter() - epoch_start_time

        # Сохраняем метрики
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(results["train"])
        history["val_loss"].append(results["val"])
        history["val_perplexity"].append(val_perplexity)
        history["learning_rate"].append(current_lr)
        history["epoch_time"].append(epoch_time)

        # Выводим результаты
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {results['train']:.4f} | "
            f"Val Loss: {results['val']:.4f} | "
            f"Val PPL: {val_perplexity:.2f} | "
            f"LR: {current_lr:.6f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # Сохраняем историю обучения
        save_history(history)

        # Сохраняем Checkpoint
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": results["train"],
            "val_loss": results["val"],
            "val_perplexity": val_perplexity
        }

        checkpoint_path = CHECKPOINT_DIR / f"epoch_{epoch + 1}.pt"
        torch.save(checkpoint, checkpoint_path)

    # -----------------------------------------
    # TRAINING SUMMARY
    # -----------------------------------------

    # -----------------------------------------
    # VRAM MEASUREMENTS
    # -----------------------------------------

    if device.type == "cuda":
        torch.cuda.synchronize(device)

        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)

        training_memory = peak_allocated - vram_before

        print("\n--- VRAM Measurements ---")
        print(f"VRAM before training: {vram_before / 1024**3:.3f} GiB")
        print(f"Peak allocated VRAM: {peak_allocated / 1024**3:.3f} GiB")
        print(f"Peak reserved VRAM: {peak_reserved / 1024**3:.3f} GiB")
        print(f"Additional training VRAM: {training_memory / 1024**3:.3f} GiB")
    else:
        print("\nVRAM measurements unavailable: CUDA is not being used.")

    if device == "cuda":
        torch.cuda.synchronize()

    total_time = time.perf_counter() - total_start_time

    print("\n--- Training Finished ---")
    print(f"Общее время обучения: {total_time / 60:.2f} минут")
    print(f"Итоговый Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"Итоговый Val Loss: {history['val_loss'][-1]:.4f}")
    print(f"Итоговый Val PPL: {history['val_perplexity'][-1]:.2f}")

    print("\nРезультаты сохранены:")
    print("- training_history.json")
    print("- checkpoints/")
