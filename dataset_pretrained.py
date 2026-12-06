from pathlib import Path

import torch
from torch.utils.data import TensorDataset, DataLoader


DATA_DIR = Path("data/pretrained")

BATCH_SIZE = 4


def load_data():
    train_blocks = torch.load(
        DATA_DIR / "train_blocks.pt",
        map_location="cpu"
    )

    val_blocks = torch.load(
        DATA_DIR / "val_blocks.pt",
        map_location="cpu"
    )

    return train_blocks, val_blocks


def create_dataloaders():
    train_blocks, val_blocks = load_data()

    # Создаём Dataset.
    train_dataset = TensorDataset(train_blocks)
    val_dataset = TensorDataset(val_blocks)

    # Создаём DataLoader.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )

    return train_loader, val_loader


def main():
    train_loader, val_loader = create_dataloaders()

    print("--- DataLoader ---")
    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # Получаем один batch.
    batch = next(iter(train_loader))
    input_ids = batch[0]

    print("\n--- First Batch ---")
    print("Input shape:", input_ids.shape)
    print("Data type:", input_ids.dtype)
    print("Device:", input_ids.device)

    # Декодируем первую последовательность обратно в текст.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert/distilgpt2"
    )

    decoded_text = tokenizer.decode(input_ids[0])

    print("\n--- Decoded Text ---")
    print(decoded_text[:500])


if __name__ == "__main__":
    main()
