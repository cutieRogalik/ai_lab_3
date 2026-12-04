
from pathlib import Path
import requests

# URL исходного датасета Tiny Shakespeare
URL = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

# Папка для сохранения
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

FILE_PATH = DATA_DIR / "tiny_shakespeare.txt"

print("Загрузка Tiny Shakespeare...")

response = requests.get(URL, timeout=60)
response.raise_for_status()

text = response.text

# Сохраняем исходный текст
FILE_PATH.write_text(text, encoding="utf-8")

print("\nДатасет успешно загружен!")
print("Файл:", FILE_PATH)
print("Размер файла:", FILE_PATH.stat().st_size, "байт")

# Основная информация
print("\nХарактеристики датасета:")
print("Количество символов:", len(text))
print("Количество строк:", len(text.splitlines()))
print("Количество уникальных символов:", len(set(text)))

print("\nПервые 500 символов:")
print(text[:500])
