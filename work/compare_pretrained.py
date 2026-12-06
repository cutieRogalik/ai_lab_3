
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# Настройки
MODEL_NAME = "distilbert/distilgpt2"
FINETUNED_PATH = "checkpoints/distilgpt2_finetuned/epoch_3"

DATA_PATH = "data/tiny_shakespeare.txt"

BLOCK_SIZE = 256
BATCH_SIZE = 4


def get_validation_text():
    text = Path(DATA_PATH).read_text(encoding="utf-8")

    # Используем точно такое же разбиение, как для собственной GPT
    split_index = int(len(text) * 0.9)
    split_index = text.rfind("\n", 0, split_index) + 1

    val_text = text[split_index:]

    return val_text


def evaluate_model(model, token_ids, device):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    # Разбиваем последовательность на блоки одинаковой длины
    num_blocks = len(token_ids) // BLOCK_SIZE
    usable_length = num_blocks * BLOCK_SIZE

    token_ids = token_ids[:usable_length]
    blocks = token_ids.view(num_blocks, BLOCK_SIZE)

    with torch.no_grad():
        for start in range(0, num_blocks, BATCH_SIZE):
            batch = blocks[start:start + BATCH_SIZE].to(device)

            outputs = model(
                input_ids=batch,
                labels=batch
            )

            # Модель предсказывает следующий токен,
            # поэтому первый токен каждого блока не учитывается
            predicted_tokens = batch.size(0) * (batch.size(1) - 1)

            total_loss += outputs.loss.item() * predicted_tokens
            total_tokens += predicted_tokens

    average_loss = total_loss / total_tokens
    perplexity = math.exp(average_loss)

    return average_loss, perplexity, num_blocks, len(token_ids)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    # Получаем общий validation-текст
    val_text = get_validation_text()

    print("Символов в validation:", len(val_text))

    # Загружаем токенизатор дообученной модели
    tokenizer = AutoTokenizer.from_pretrained(FINETUNED_PATH)

    encoded = tokenizer(
        val_text,
        add_special_tokens=False,
        return_tensors="pt"
    )

    token_ids = encoded["input_ids"][0]

    print("BPE-токенов:", len(token_ids))

    # Оценка исходной модели
    print("\n--- Original DistilGPT2 ---")

    original_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    original_model.to(device)

    original_loss, original_ppl, blocks, used_tokens = evaluate_model(
        original_model, token_ids, device
    )

    print("Validation Loss:", round(original_loss, 4))
    print("Perplexity:", round(original_ppl, 2))

    del original_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Оценка дообученной модели
    print("\n--- Fine-tuned DistilGPT2 ---")

    finetuned_model = AutoModelForCausalLM.from_pretrained(FINETUNED_PATH)
    finetuned_model.to(device)

    finetuned_loss, finetuned_ppl, _, _ = evaluate_model(
        finetuned_model, token_ids, device
    )

    print("Validation Loss:", round(finetuned_loss, 4))
    print("Perplexity:", round(finetuned_ppl, 2))

    print("\n--- Evaluation information ---")
    print("Количество блоков:", blocks)
    print("Использовано BPE-токенов:", used_tokens)
    print("Размер блока:", BLOCK_SIZE)

    del finetuned_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
