from pathlib import Path
import torch

from tokenizer import CharTokenizer


# 1. Загружаем исходный текст
DATA_PATH = Path("data/tiny_shakespeare.txt")
text = DATA_PATH.read_text(encoding="utf-8")

print("Всего символов:", len(text))


# 2. Разделяем текст на Train и Validation
split_index = int(len(text) * 0.9)

# Переносим границу на конец строки
split_index = text.rfind("\n", 0, split_index) + 1

train_text = text[:split_index]
val_text = text[split_index:]


# 3. Создаём и обучаем токенизатор
tokenizer = CharTokenizer()
tokenizer.fit(train_text)


# 4. Преобразуем тексты в числовые последовательности
train_ids = tokenizer.encode(train_text)
val_ids = tokenizer.encode(val_text)


# 5. Сохраняем токенизатор
import json

with open("data/vocab.json", "w", encoding="utf-8") as file:
    json.dump(
        tokenizer.char_to_id,
        file,
        ensure_ascii=False,
        indent=4
    )


# 6. Сохраняем числовые последовательности
torch.save(
    torch.tensor(train_ids, dtype=torch.long),
    "data/train_ids.pt"
)

torch.save(
    torch.tensor(val_ids, dtype=torch.long),
    "data/val_ids.pt"
)


# 7. Проверяем обратное преобразование
decoded_text = tokenizer.decode(train_ids[:100])

print("\nИсходный текст:")
print(train_text[:100])

print("\nПосле токенизации и декодирования:")
print(decoded_text)


# 8. Выводим характеристики
print("\nРезультаты подготовки:")
print("Train:", len(train_ids))
print("Validation:", len(val_ids))
print("Размер словаря:", len(tokenizer.char_to_id))
