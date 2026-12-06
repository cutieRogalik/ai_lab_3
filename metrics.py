def calculate_distinct_n(text, n):
    # Проверяем, достаточно ли символов для n-грамм
    if len(text) < n:
        return 0.0

    # Создаём все n-граммы
    ngrams = [
        text[i:i + n]
        for i in range(len(text) - n + 1)
    ]

    # Получаем количество уникальных n-грамм
    unique_ngrams = set(ngrams)

    # Вычисляем Distinct-n
    return len(unique_ngrams) / len(ngrams)


def calculate_all_metrics(text):
    return {
        "Distinct-1": calculate_distinct_n(text, 1),
        "Distinct-2": calculate_distinct_n(text, 2),
        "Distinct-3": calculate_distinct_n(text, 3)
    }

def evaluate_generation(text, prompt="ROMEO:"):
    # Убираем исходный промпт, если он присутствует
    if text.startswith(prompt):
        text = text[len(prompt):]

    return calculate_all_metrics(text)


if __name__ == "__main__":
    example = "ababab"

    metrics = calculate_all_metrics(example)

    print("Текст:", example)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
