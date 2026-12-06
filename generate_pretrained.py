import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_NAME = "distilbert/distilgpt2"
FINETUNED_PATH = "checkpoints/distilgpt2_finetuned/epoch_3"

PROMPT = "ROMEO:\n"

MAX_NEW_TOKENS = 300
TEMPERATURE = 0.8
TOP_P = 0.9


def generate_text(model, tokenizer, prompt, device):
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }
    with torch.no_grad():
        logits = model(**inputs).logits[:, -1, :]
        probabilities = torch.softmax(logits, dim=-1)

        top_probs, top_ids = torch.topk(probabilities, k=10, dim=-1)

    print("\nТоп-10 следующих токенов:")
    for token_id, probability in zip(top_ids[0], top_probs[0]):
        token = tokenizer.decode([token_id.item()])
        print(f"ID: {token_id.item():5d} | Token: {repr(token):15s} | P: {probability.item():.4f}")

    torch.manual_seed(42)
    if device == "cuda":
        torch.cuda.manual_seed_all(42)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            min_new_tokens=50,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_ids = output[0][inputs["input_ids"].shape[1]:]

    print("Первые 30 ID:", generated_ids[:30].tolist())

    print(
        "Первые 30 токенов:",
        tokenizer.convert_ids_to_tokens(generated_ids[:30].tolist())
    )

    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

    print("Текст в repr:", repr(generated_text))

    return generated_text


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Исходная предобученная модель.
    print("\nЗагрузка исходной модели...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    base_model.to(device)
    base_model.eval()

    base_text = generate_text(
        base_model, tokenizer, PROMPT, device
    )

    print("\n--- Original DistilGPT2 ---")
    print(base_text)

    del base_model
    if device == "cuda":
        torch.cuda.empty_cache()

    # Модель после Fine-Tuning.
    print("\nЗагрузка Fine-Tuned модели...")
    finetuned_model = AutoModelForCausalLM.from_pretrained(
        FINETUNED_PATH
    )
    finetuned_model.to(device)
    finetuned_model.eval()

    finetuned_text = generate_text(
        finetuned_model, tokenizer, PROMPT, device
    )

    print("\n--- Fine-Tuned DistilGPT2 ---")
    print(finetuned_text)


if __name__ == "__main__":
    main()
