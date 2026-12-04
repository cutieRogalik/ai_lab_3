class CharTokenizer:
    def __init__(self):
        # Словарь: символ -> числовой ID
        self.char_to_id = {}

        # Обратный словарь: ID -> символ
        self.id_to_char = {}

    def fit(self, text):
        # Получаем все уникальные символы
        chars = sorted(set(text))

        # Добавляем специальный токен неизвестного символа
        chars.append("<UNK>")

        # Создаём соответствие символов и ID
        self.char_to_id = {
            char: index
            for index, char in enumerate(chars)
        }

        # Создаём обратное соответствие
        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }

    def encode(self, text):
        # ID для неизвестных символов
        unk_id = self.char_to_id["<UNK>"]

        # Преобразуем каждый символ в ID
        return [
            self.char_to_id.get(char, unk_id)
            for char in text
        ]

    def decode(self, tokens):
        # Преобразуем ID обратно в символы
        return "".join(
            self.id_to_char[token]
            for token in tokens
        )
