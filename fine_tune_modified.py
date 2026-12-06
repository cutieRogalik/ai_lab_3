import json
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset_pretrained import create_dataloaders


MODEL_NAME = "distilbert/distilgpt2"

EPOCHS = 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

OUTPUT_DIR = Path("checkpoints/distilgpt2_timing_run")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sync_cuda():
    """Wait for queued CUDA operations so elapsed-time measurements are accurate."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate(model, data_loader, device):
    model.eval()

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch[0].to(device)

            outputs = model(
                input_ids=input_ids,
                labels=input_ids
            )

            batch_size = input_ids.size(0)

            total_loss += outputs.loss.item() * batch_size
            total_examples += batch_size

    average_loss = total_loss / total_examples

    return average_loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)

    # 1. Загружаем DataLoader.
    train_loader, val_loader = create_dataloaders()

    # 2. Загружаем предобученную модель.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model = model.to(device)

    # Во время обучения отключаем cache.
    model.config.use_cache = False

    print("\n--- Model ---")
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # 3. Создаём оптимизатор.
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    history = []

    # Начальная оценка до Fine-Tuning.
    initial_val_loss = evaluate(model, val_loader, device)

    print("\n--- Initial Evaluation ---")
    print(f"Validation Loss: {initial_val_loss:.4f}")
    print(f"Validation Perplexity: {torch.exp(torch.tensor(initial_val_loss)).item():.2f}")

    # 4. Обучение и замер вычислительных затрат.
    print("\n--- Fine-Tuning ---")

    total_training_time = 0.0

    # Начинаем замер после загрузки модели и начальной оценки.
    # Поэтому total fine-tuning time не включает загрузку модели.
    sync_cuda()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    total_start_time = time.perf_counter()

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        total_batches = 0

        sync_cuda()
        epoch_start_time = time.perf_counter()

        for batch in train_loader:
            input_ids = batch[0].to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                labels=input_ids
            )

            loss = outputs.loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM
            )

            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        sync_cuda()
        epoch_training_time = time.perf_counter() - epoch_start_time
        total_training_time += epoch_training_time

        train_loss = total_loss / total_batches

        # Оценка на Validation.
        val_loss = evaluate(model, val_loader, device)
        val_perplexity = torch.exp(torch.tensor(val_loss)).item()

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_perplexity": val_perplexity
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val PPL: {val_perplexity:.2f} | "
            f"Train Time: {epoch_training_time:.2f} sec"
        )

        # Сохраняем checkpoint после каждой эпохи один раз.
        model.config.use_cache = True
        epoch_dir = OUTPUT_DIR / f"epoch_{epoch + 1}"
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)
        model.config.use_cache = False

    sync_cuda()
    total_finetuning_time = time.perf_counter() - total_start_time

    # Включаем cache обратно для последующей генерации.
    model.config.use_cache = True

    # Выводим измеренные вычислительные затраты.
    print("\n--- Resource Measurements ---")
    print(f"Pure training time: {total_training_time:.2f} seconds")
    print(f"Total fine-tuning time: {total_finetuning_time:.2f} seconds")

    if torch.cuda.is_available():
        peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        print(f"Peak allocated VRAM: {peak_allocated:.2f} GiB")
        print(f"Peak reserved VRAM: {peak_reserved:.2f} GiB")
    else:
        print("CUDA memory measurements unavailable.")

    # Сохраняем историю обучения.
    with open(OUTPUT_DIR / "training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)

    print("\nОбучение завершено.")
    print("Модель сохранена в:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
