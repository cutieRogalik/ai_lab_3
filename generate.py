import json
import torch

from pathlib import Path
from model import GPTLanguageModel
from dataset import BLOCK_SIZE
from metrics import evaluate_generation


# Устройство для вычислений
device = "cuda" if torch.cuda.is_available() else "cpu"

# Выбираем checkpoint
CHECKPOINT_PATH = Path("checkpoints/epoch_10.pt")

# Путь к словарю
VOCAB_PATH = Path("data/vocab.json")

# Начальный текст
PROMPT = "ROMEO:"

# Количество генерируемых символов
MAX_NEW_TOKENS = 500


# Загружаем словарь
with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    char_to_id = json.load(file)

# Создаём обратный словарь
id_to_char = {
    int(token_id): char
    for char, token_id in char_to_id.items()
}


# Преобразуем текст в последовательность ID
def encode(text):
    return [
        char_to_id.get(char, char_to_id["<UNK>"])
        for char in text
    ]


# Преобразуем последовательность ID обратно в текст
def decode(tokens):
    return "".join(
        id_to_char[token_id]
        for token_id in tokens
    )


# Создаём модель
model = GPTLanguageModel().to(device)

# Загружаем checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

# Переводим модель в режим оценки
model.eval()


# Кодируем начальный текст
encoded_prompt = encode(PROMPT)

# Создаём входной тензор
context = torch.tensor(
    [encoded_prompt],
    dtype=torch.long,
    device=device
)

# Генерируем текст с разными значениями p
for p in [0.5, 0.8, 0.95]:
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    generated_tokens = model.generate_top_p(
        context,
        MAX_NEW_TOKENS,
        top_p=p
    )

    generated_text = decode(
        generated_tokens[0].tolist()
    )
    

    print(f"\n--- Top-p = {p} ---")
    print(generated_text)
    print("\n--- Distinct-n ---")
    
    metrics = evaluate_generation(generated_text, PROMPT)
    
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

# Генерируем текст с разными значениями k
for k in [10, 20, 40]:
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    generated_tokens = model.generate_top_k(
        context,
        MAX_NEW_TOKENS,
        top_k=k
    )

    generated_text = decode(
        generated_tokens[0].tolist()
    )

    print(f"\n--- Top-k = {k} ---")
    print(generated_text)
    print("\n--- Distinct-n ---")
    metrics = evaluate_generation(generated_text, PROMPT)
    
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

# Генерируем текст с разными температурами
for temperature in [0.5, 1.0, 1.5]:
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    generated_tokens = model.generate_temperature(
        context,
        MAX_NEW_TOKENS,
        temperature=temperature
    )

    generated_text = decode(
        generated_tokens[0].tolist()
    )

    print(f"\n--- Temperature = {temperature} ---")
    print(generated_text)
    print("\n--- Distinct-n ---")
    metrics = evaluate_generation(generated_text, PROMPT)
    
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

# Генерируем текст с помощью Greedy Decoding
generated_tokens = model.generate_greedy(
    context,
    MAX_NEW_TOKENS
)

# Декодируем результат
generated_text = decode(
    generated_tokens[0].tolist()
)

print("\n--- Greedy Text ---")
print(generated_text)

print("\n--- Distinct-n ---")

metrics = evaluate_generation(generated_text, PROMPT)

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")



# print("Устройство:", device)
# print("Checkpoint:", CHECKPOINT_PATH)
# print("Эпоха обучения:", checkpoint["epoch"])
# print("\n--- Generated Text ---")
# print(generated_text)
