import json
from pathlib import Path
import matplotlib.pyplot as plt

# Пути к файлам
HISTORY_PATH = Path("training_history.json")
RESULTS_DIR = Path("results")

# Создаём папку для графиков, если её ещё нет
RESULTS_DIR.mkdir(exist_ok=True)

# Загружаем историю обучения
with open(HISTORY_PATH, "r", encoding="utf-8") as file:
    history = json.load(file)

epochs = history["epoch"]
train_loss = history["train_loss"]
val_loss = history["val_loss"]
val_perplexity = history["val_perplexity"]

# График 1: Train Loss и Validation Loss
plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    label="Train Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="s",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.xticks(epochs)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS_DIR / "loss.png", dpi=300)
plt.show()

# График 2: Validation Perplexity
plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    val_perplexity,
    marker="o",
    label="Validation Perplexity"
)

plt.xlabel("Epoch")
plt.ylabel("Perplexity")
plt.title("Validation Perplexity")
plt.xticks(epochs)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS_DIR / "perplexity.png", dpi=300)
plt.show()

print("Графики сохранены:")
print(RESULTS_DIR / "loss.png")
print(RESULTS_DIR / "perplexity.png")
