import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import (
    load_data,
    get_batch,
    BATCH_SIZE,
    BLOCK_SIZE
)


# Параметры модели
VOCAB_SIZE = 66
D_MODEL = 128
DROPOUT = 0.1
N_LAYERS = 2


class TokenPositionEmbedding(nn.Module):

    def __init__(self):
        super().__init__()

        # Векторное представление каждого токена
        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            D_MODEL
        )

        # Векторное представление каждой позиции
        self.position_embedding = nn.Embedding(
            BLOCK_SIZE,
            D_MODEL
        )

        # Dropout для регуляризации
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):

        # Размер входного пакета: (B, T)
        batch_size, sequence_length = x.shape

        # Получаем embeddings токенов: (B, T, C)
        token_embeddings = self.token_embedding(x)

        # Создаём номера позиций: (T,)
        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        # Получаем embeddings позиций: (T, C)
        position_embeddings = self.position_embedding(positions)

        # Складываем представления токенов и позиций
        result = token_embeddings + position_embeddings

        # Применяем dropout
        result = self.dropout(result)

        return result


# Количество голов внимания
N_HEADS = 4


class CausalSelfAttention(nn.Module):

    def __init__(self):
        super().__init__()

        # Проверяем, что размерность делится на количество голов
        assert D_MODEL % N_HEADS == 0

        # Размерность одной головы
        self.head_size = D_MODEL // N_HEADS

        # Преобразования для Query, Key и Value
        self.query = nn.Linear(D_MODEL, D_MODEL)
        self.key = nn.Linear(D_MODEL, D_MODEL)
        self.value = nn.Linear(D_MODEL, D_MODEL)

        # Объединение результатов всех голов
        self.projection = nn.Linear(D_MODEL, D_MODEL)

        # Dropout для регуляризации
        self.attention_dropout = nn.Dropout(DROPOUT)
        self.output_dropout = nn.Dropout(DROPOUT)

        # Создаём причинную маску
        mask = torch.tril(
            torch.ones(BLOCK_SIZE, BLOCK_SIZE)
        )

        # Регистрируем маску как буфер модели
        self.register_buffer("causal_mask", mask)

    def forward(self, x):

        # Получаем размеры входного тензора
        batch_size, sequence_length, channels = x.shape

        # Вычисляем Query, Key и Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Разделяем представления на несколько голов
        q = q.view(
            batch_size,
            sequence_length,
            N_HEADS,
            self.head_size
        )

        k = k.view(
            batch_size,
            sequence_length,
            N_HEADS,
            self.head_size
        )

        v = v.view(
            batch_size,
            sequence_length,
            N_HEADS,
            self.head_size
        )

        # Переставляем размерности:
        # (B, T, Heads, HeadSize)
        # -> (B, Heads, T, HeadSize)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Вычисляем оценки внимания
        scores = q @ k.transpose(-2, -1)

        # Масштабируем оценки
        scores = scores / (self.head_size ** 0.5)

        # Запрещаем смотреть на будущие токены
        mask = self.causal_mask[:sequence_length, :sequence_length]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        # Преобразуем оценки в веса внимания
        weights = torch.softmax(scores, dim=-1)

        # Применяем dropout к весам внимания
        weights = self.attention_dropout(weights)

        # Получаем взвешенные комбинации Value
        output = weights @ v

        # Объединяем результаты всех голов
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            D_MODEL
        )

        # Финальная линейная проекция
        output = self.projection(output)

        # Dropout после проекции
        output = self.output_dropout(output)

        return output

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(D_MODEL, 4 * D_MODEL),
            nn.GELU(),
            nn.Linear(4 * D_MODEL, D_MODEL),
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()

        # Нормализация перед Attention
        self.ln1 = nn.LayerNorm(D_MODEL)

        # Multi-Head Self-Attention
        self.attention = CausalSelfAttention()

        # Нормализация перед FFN
        self.ln2 = nn.LayerNorm(D_MODEL)

        # Feed-Forward Network
        self.feed_forward = FeedForward()

    def forward(self, x):
        # Первый этап: Attention + Residual Connection
        x = x + self.attention(self.ln1(x))

        # Второй этап: FFN + Residual Connection
        x = x + self.feed_forward(self.ln2(x))

        return x


class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Преобразование токенов в векторы
        self.embedding = TokenPositionEmbedding()

        # Последовательность из двух Transformer Block
        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(N_LAYERS)]
        )

        # Финальная нормализация
        self.ln_f = nn.LayerNorm(D_MODEL)

        # Преобразование векторов в оценки для символов словаря
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE)

    def forward(self, x, targets=None):
        # Embedding
        x = self.embedding(x)

        # Transformer Blocks
        x = self.blocks(x)

        # Финальная нормализация
        x = self.ln_f(x)

        # Получаем оценки для каждого символа словаря
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            batch_size, sequence_length, vocab_size = logits.shape

            loss = F.cross_entropy(
                logits.reshape(batch_size * sequence_length, vocab_size),
                targets.reshape(batch_size * sequence_length)
            )

        return logits, loss


    @torch.no_grad()
    def generate_top_p(
        self,
        idx,
        max_new_tokens,
        top_p=0.9,
        unk_token_id=65
    ):
        for _ in range(max_new_tokens):
            # Оставляем последние BLOCK_SIZE токенов
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Получаем logits
            logits, loss = self(idx_cond)

            # Берём последнюю позицию
            logits = logits[:, -1, :]

            # Исключаем <UNK>
            logits[:, unk_token_id] = float("-inf")

            # Сортируем logits по убыванию
            sorted_logits, sorted_indices = torch.sort(
                logits,
                descending=True,
                dim=-1
            )

            # Преобразуем отсортированные logits в вероятности
            sorted_probs = torch.softmax(
                sorted_logits,
                dim=-1
            )

            # Вычисляем накопленные вероятности
            cumulative_probs = torch.cumsum(
                sorted_probs,
                dim=-1
            )

            # Определяем токены, которые нужно удалить
            sorted_indices_to_remove = cumulative_probs > top_p

            # Сдвигаем маску на одну позицию вправо
            sorted_indices_to_remove[..., 1:] = (
                sorted_indices_to_remove[..., :-1].clone()
            )

            # Первый токен всегда оставляем
            sorted_indices_to_remove[..., 0] = False

            # Создаём маску в исходном порядке токенов
            indices_to_remove = torch.zeros_like(
                logits,
                dtype=torch.bool
            )

            indices_to_remove.scatter_(
                dim=-1,
                index=sorted_indices,
                src=sorted_indices_to_remove
            )

            # Удаляем токены за пределами Top-p
            logits[indices_to_remove] = float("-inf")

            # Получаем итоговое распределение
            probabilities = torch.softmax(logits, dim=-1)

            # Случайно выбираем следующий токен
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Добавляем токен к последовательности
            idx = torch.cat((idx, next_token), dim=1)

        return idx


    @torch.no_grad()
    def generate_top_k(
        self,
        idx,
        max_new_tokens,
        top_k=10,
        unk_token_id=65
    ):
        for _ in range(max_new_tokens):
            # Оставляем последние BLOCK_SIZE токенов
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Получаем logits
            logits, loss = self(idx_cond)

            # Берём последнюю позицию
            logits = logits[:, -1, :]

            # Исключаем <UNK>
            logits[:, unk_token_id] = float("-inf")

            # Находим k наибольших значений
            top_k_values, _ = torch.topk(
                logits,
                k=top_k,
                dim=-1
            )

            # Находим минимальный logit среди выбранных k
            threshold = top_k_values[:, -1].unsqueeze(-1)

            # Убираем все токены за пределами Top-k
            logits[logits < threshold] = float("-inf")

            # Преобразуем оставшиеся logits в вероятности
            probabilities = torch.softmax(logits, dim=-1)

            # Случайно выбираем следующий токен
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Добавляем его к последовательности
            idx = torch.cat((idx, next_token), dim=1)

        return idx


    
    @torch.no_grad()
    def generate_temperature(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        unk_token_id=65
    ):
        for _ in range(max_new_tokens):
            # Оставляем последние BLOCK_SIZE токенов
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Получаем logits
            logits, loss = self(idx_cond)

            # Берём последнюю позицию
            logits = logits[:, -1, :]

            # Исключаем <UNK>
            logits[:, unk_token_id] = float("-inf")

            # Изменяем распределение вероятностей
            logits = logits / temperature

            # Преобразуем logits в вероятности
            probabilities = torch.softmax(logits, dim=-1)

            # Случайно выбираем следующий токен
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Добавляем токен к последовательности
            idx = torch.cat((idx, next_token), dim=1)

        return idx

    
    @torch.no_grad()
    def generate_greedy(self, idx, max_new_tokens, unk_token_id=65):
        for _ in range(max_new_tokens):
            # Оставляем только последние BLOCK_SIZE токенов
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Получаем logits модели
            logits, loss = self(idx_cond)

            # Берём предсказания только для последней позиции
            logits = logits[:, -1, :]

            # Запрещаем генерацию токена <UNK>
            logits[:, unk_token_id] = float("-inf")

            # Выбираем токен с максимальным logit
            next_token = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

            # Добавляем выбранный токен к последовательности
            idx = torch.cat((idx, next_token), dim=1)

        return idx

    
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):

            # Оставляем последние BLOCK_SIZE токенов
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Получаем предсказания модели
            logits, loss = self(idx_cond)

            # Берём предсказания последней позиции
            logits = logits[:, -1, :]

            # Запрещаем генерацию токена <UNK>
            logits[:, 65] = float("-inf")

            # Преобразуем logits в вероятности
            probabilities = torch.softmax(logits, dim=-1)

            # Выбираем следующий токен случайным образом
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Добавляем токен к последовательности
            idx = torch.cat((idx, next_token), dim=1)

        return idx



if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_data, val_data = load_data()

    x, y = get_batch(
        train_data,
        BATCH_SIZE,
        BLOCK_SIZE,
        device
    )

    # Создаём Embedding
    embedding = TokenPositionEmbedding().to(device)

    # Создаём Multi-Head Attention
    attention = CausalSelfAttention().to(device)

    # Получаем векторные представления
    embedding_output = embedding(x)


    # Создаём Transformer Block
    transformer_block = TransformerBlock().to(device)

    # Передаём Embedding через весь блок
    block_output = transformer_block(embedding_output)

    # Считаем параметры
    block_params = sum(
        p.numel() for p in transformer_block.parameters()
    )

    print("\n--- Transformer Block ---")
    print("Размер входа:", embedding_output.shape)
    print("Размер выхода:", block_output.shape)
    print("Количество параметров:", block_params)
    print("Все значения конечны:", torch.isfinite(block_output).all().item())
    print("Устройство результата:", block_output.device)


    # Передаём их через Attention
    attention_output = attention(embedding_output)

    
    # Создаём Feed-Forward Network
    feed_forward = FeedForward().to(device)

    # Передаём результат Attention в FFN
    ffn_output = feed_forward(attention_output)

    # Считаем количество параметров
    ffn_params = sum(
        p.numel() for p in feed_forward.parameters()
    )

        # Создаём полноценную языковую модель
    model = GPTLanguageModel().to(device)

    # Передаём входные данные и правильные ответы
    logits, loss = model(x, y)

    # Считаем количество параметров
    model_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\n--- GPT Language Model ---")
    print("Размер входа:", x.shape)
    print("Размер Logits:", logits.shape)
    print("Размер Targets:", y.shape)
    print("Начальный Loss:", loss.item())
    print("Количество параметров:", model_params)
    print("Все значения конечны:", torch.isfinite(logits).all().item())
    print("Устройство результата:", logits.device)

    print("\n--- Feed-Forward Network ---")
    print("Размер входа FFN:", attention_output.shape)
    print("Размер выхода FFN:", ffn_output.shape)
    print("Количество параметров FFN:", ffn_params)
    print("Все значения конечны:", torch.isfinite(ffn_output).all().item())
    print("Устройство результата:", ffn_output.device)


    print("Устройство:", device)

    print("\nРазмер входного тензора:")
    print(x.shape)

    print("\nРазмер Embedding:")
    print(embedding_output.shape)

    print("\nРазмер результата Attention:")
    print(attention_output.shape)

    print("\nКоличество параметров Embedding:")
    print(sum(
        p.numel()
        for p in embedding.parameters()
    ))

    print("\nКоличество параметров Attention:")
    print(sum(
        p.numel()
        for p in attention.parameters()
    ))

    print("\nОбщее количество параметров:")
    print(
        sum(p.numel() for p in embedding.parameters())
        +
        sum(p.numel() for p in attention.parameters())
    )

    print("\nВсе значения конечны:")
    print(torch.isfinite(attention_output).all().item())

    print("\nУстройство результата:")
    print(attention_output.device)
