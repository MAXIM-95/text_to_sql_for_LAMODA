from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from sft.dataset_generator import SCHEMAS

TEST_CASES = [
    (
        "clickhouse",
        "Дай топ-5 товаров по выручке за последние 7 дней",
    ),
    (
        "clickhouse",
        "Сколько заказов включают тег хит_продаж?",
    ),
    (
        "clickhouse",
        "Покажи категории, где общая выручка больше 100000",
    ),
    (
        "clickhouse",
        "Покажи продажи за период с 2026-11-01 по 2026-11-20 по дням",
    ),
    (
        "postgres",
        "Сколько покупателей зарегистрировалось в городе Казань?",
    ),
    (
        "postgres",
        "Перечисли все склады с адресами в Москве",
    ),
    (
        "hybrid",
        "Покажи выручку продаж по городам складов",
    ),
    (
        "hybrid",
        "Покажи выручку продаж по городам покупателей",
    ),
]


def main() -> None:
    base_model_name = "Qwen/Qwen2.5-3B-Instruct" #имя базовой модели 
    adapter_dir = Path("outputs/qwen2.5-3b-sql-lora/final_adapter") #путь, где был сохоранен LoRA адаптер и токенизатор

    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Не найден адаптер по пути {adapter_dir}. Сначала запусти: python sft/train.py"
        )

    #Загружаем токенизатор из adapter_dir и гарантируем наличие pad_token
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    #конфигурация 4-битной квантизации NF4 с вычислениями в bfloat16 (при обучении делалось также)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    #загружается квантованная базовая модель на GPU
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir)) #подключает веса LoRA из adapter_dir поверх базовых слоёв
    model.eval() #переводит модель в режим инференса (отключает dropout и переводит слои в режим оценки)

    system_prompt = (
        "Ты — аналитический SQL-ассистент. Генерируй только валидный SQL-запрос "
        "под указанный диалект и схему без лишних пояснений и markdown-оформления."
    )

    #Для каждого кейса подбирается схема под dialect (с fallback на hybrid) и собирается user_prompt в том же формате
    for dialect, question in TEST_CASES:
        schema = SCHEMAS.get(dialect, SCHEMAS["hybrid"])
        user_prompt = (
            f"Диалект: {dialect.upper()}\n"
            f"Схема:\n{schema}\n\n"
            f"Вопрос: {question}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        #подставляет спецтокены чата Qwen 2.5 и открывает блок ответа ассистента
        prompt_text = tokenizer.apply_chat_template( 
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        #токенизируем строку в PyTorch-тензоры и переносим на то же устройство, где лежит модель
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        with torch.no_grad(): #отключает расчёт градиентов – при генерации они не нужны
            outputs = model.generate( #возвращает исходные токены промпта вместе со сгенерированными
                **inputs,
                max_new_tokens=200, #лимит длины генерируемого SQL в новых токенах
                do_sample=False, #жадный/детерминированный выбор наиболее вероятного токена на каждом шаге (удобно для воспроизводимой проверки SQL)
                temperature=0.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:] #отрезает входной промпт и оставляет только новые токены, сгенерированные моделью
        sql_result = tokenizer.decode(generated_ids, skip_special_tokens=True).strip() #превращает токены обратно в строку SQL и убирает лишние пробелы/переносы по краям

        print("=" * 70)
        print(f"Диалект : {dialect.upper()}")
        print(f"Вопрос   : {question}")
        print(f"SQL      :\n{sql_result}")


if __name__ == "__main__":
    main()