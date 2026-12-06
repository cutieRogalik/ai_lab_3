
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer


MODEL_NAME = "distilbert/distilgpt2"

DATA_PATH = Path("data/tiny_shakespeare.txt")
OUTPUT_DIR = Path("data/pretrained")

BLOCK_SIZE = 256
TRAIN_RATIO = 0.9


def split_text(text):
    split_position = int(len(text) * TRAIN_RATIO)

    # Сдвигаем границу до конца строки,
    # чтобы не разрезать строку между выборками.
    while split_position < len(text) and text[split_position] != "\n":
        split_position += 1

    train_text = text[:split_position]
    val_text = text[split_position:]

    return train_text, val_text


def tokenize_text(text, tokenizer):
    encoded = tokenizer(
        text,
        add_special_tokens=False
    )

    return torch.tensor(encoded["input_ids"], dtype=torch.long)


def create_blocks(token_ids, block_size):
    # Оставляем только полные блоки.
    usable_length = (len(token_ids) // block_size) * block_size

    token_ids = token_ids[:usable_length]

    # Каждый блок содержит block_size токенов.
    blocks = token_ids.view(-1, block_size)

    return blocks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)

    # 1. Загружаем исходный текст.
    text = DATA_PATH.read_text(encoding="utf-8")

    print("\n--- Original Text ---")
    print("Количество символов:", len(text))

    # 2. Разделяем текст.
    train_text, val_text = split_text(text)

    print("\n--- Text Split ---")
    print("Train characters:", len(train_text))
    print("Validation characters:", len(val_text))

    # 3. Загружаем BPE-токенизатор.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("\n--- Tokenization ---")

    train_ids = tokenize_text(train_text, tokenizer)
    val_ids = tokenize_text(val_text, tokenizer)

    print("Train tokens:", len(train_ids))
    print("Validation tokens:", len(val_ids))
    print("Vocabulary size:", tokenizer.vocab_size)

    # 4. Разбиваем последовательности на блоки.
    train_blocks = create_blocks(train_ids, BLOCK_SIZE)
    val_blocks = create_blocks(val_ids, BLOCK_SIZE)

    print("\n--- Blocks ---")
    print("Block size:", BLOCK_SIZE)
    print("Train blocks:", train_blocks.shape)
    print("Validation blocks:", val_blocks.shape)

    # 5. Сохраняем данные.
    torch.save(train_blocks, OUTPUT_DIR / "train_blocks.pt")
    torch.save(val_blocks, OUTPUT_DIR / "val_blocks.pt")

    metadata = {
        "model_name": MODEL_NAME,
        "block_size": BLOCK_SIZE,
        "vocab_size": tokenizer.vocab_size,
        "train_characters": len(train_text),
        "val_characters": len(val_text),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_blocks": len(train_blocks),
        "val_blocks": len(val_blocks)
    }

    with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("\nДанные сохранены в:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
