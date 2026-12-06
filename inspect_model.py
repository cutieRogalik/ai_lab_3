import torch
from transformers import AutoModelForCausalLM

MODEL_NAME = "distilbert/distilgpt2"

# Выбираем устройство
device = "cuda" if torch.cuda.is_available() else "cpu"

# Загружаем предобученную языковую модель
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model = model.to(device)

# Переводим модель в режим оценки
model.eval()

# Получаем конфигурацию
config = model.config

# Считаем количество параметров
total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Устройство:", device)
print("\n--- Model Configuration ---")
print("Architecture:", config.architectures)
print("Vocabulary size:", config.vocab_size)
print("Hidden size:", config.n_embd)
print("Number of layers:", config.n_layer)
print("Number of attention heads:", config.n_head)
print("Maximum context:", config.n_positions)

print("\n--- Parameters ---")
print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

print("\n--- Model Size ---")
print("Parameter dtype:", next(model.parameters()).dtype)
print("Model device:", next(model.parameters()).device)


from transformers import AutoTokenizer

# Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Тестовый текст
text = "ROMEO:\nBut, soft! What light"

# Преобразуем текст в токены
inputs = tokenizer(text, return_tensors="pt")

# Перемещаем входные данные на GPU
inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

# Отключаем вычисление градиентов
with torch.no_grad():
    outputs = model(**inputs)

# Получаем logits
logits = outputs.logits

# Последняя позиция соответствует предсказанию следующего токена
next_token_logits = logits[:, -1, :]

# Выбираем наиболее вероятный токен
next_token_id = torch.argmax(next_token_logits, dim=-1)

# Декодируем предсказание
next_token = tokenizer.decode(next_token_id)

print("\n--- Forward Pass ---")
print("Input shape:", inputs["input_ids"].shape)
print("Logits shape:", logits.shape)
print("Next token ID:", next_token_id.item())
print("Predicted next token:", repr(next_token))

