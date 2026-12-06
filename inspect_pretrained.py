
from transformers import AutoTokenizer

MODEL_NAME = "distilbert/distilgpt2"

# Загружаем предобученный токенизатор
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Текст для эксперимента
text = "ROMEO:\nBut, soft! What light through yonder window breaks?"

# Разбиваем текст на токены
tokens = tokenizer.tokenize(text)

# Получаем числовые идентификаторы токенов
token_ids = tokenizer.encode(text)

print("Исходный текст:")
print(text)

print("\nТокены BPE:")
print(tokens)

print("\nКоличество токенов:")
print(len(tokens))

print("\nID токенов:")
print(token_ids)

print("\nОбратное преобразование:")
print(tokenizer.decode(token_ids))

print("\nРазмер словаря:")
print(tokenizer.vocab_size)

print("\nМаксимальная длина контекста:")
print(tokenizer.model_max_length)
