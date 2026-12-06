from pathlib import Path

# Загружаем исходный текст
text = Path("data/tiny_shakespeare.txt").read_text(
    encoding="utf-8"
)

# Используем точно такое же разделение,
# как в prepare_data.py собственной GPT
split_index = int(len(text) * 0.9)
split_index = text.rfind("\n", 0, split_index) + 1

train_text = text[:split_index]
val_text = text[split_index:]

print("Общая длина:", len(text))
print("Train:", len(train_text))
print("Validation:", len(val_text))

print("\nПервые 200 символов Validation:")
print(repr(val_text[:200]))

print("\nПоследние 200 символов Train:")
print(repr(train_text[-200:]))

# Проверяем соответствие сохранённого character-level validation
import torch

val_ids = torch.load(
    "data/val_ids.pt",
    map_location="cpu",
    weights_only=True
)

print("\nКоличество символов в val_ids:", len(val_ids))
print("Проверка завершена.")
