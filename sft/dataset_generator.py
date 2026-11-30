import json #для сериализации примеров датасета в формат JSONL
import random
from pathlib import Path

#Описание схем таблиц (пригодится и для SFT, и для Schema Linking / промптов агента)
SCHEMAS = {
    "clickhouse": """
Таблица ClickHouse (база lamoda_analytics):
sales_fact (
    sale_id UInt32,
    order_id UInt32,
    user_id UInt32,
    sku String,
    product_name String,
    category LowCardinality(String), 
    price Float32,
    quantity UInt16,
    revenue Float32,
    warehouse_id UInt32,
    sale_date Date,
    tags Array(String)
)
""".strip(),
    "postgres": """
Таблицы PostgreSQL (база lamoda_db):
users (
    user_id SERIAL PRIMARY KEY,
    name VARCHAR(100),
    city VARCHAR(50),
    registration_date DATE
)
warehouses (
    warehouse_id SERIAL PRIMARY KEY,
    city VARCHAR(50),
    address VARCHAR(200)
)
""".strip(),
    "hybrid": """
ClickHouse (lamoda_analytics):
sales_fact (
    sale_id UInt32,
    order_id UInt32,
    user_id UInt32,
    sku String,
    product_name String,
    category LowCardinality(String),
    price Float32,
    quantity UInt16,
    revenue Float32,
    warehouse_id UInt32,
    sale_date Date,
    tags Array(String)
)

PostgreSQL (база lamoda_db):
users (
    user_id SERIAL PRIMARY KEY,
    name VARCHAR(100),
    city VARCHAR(50),
    registration_date DATE
)
warehouses (
    warehouse_id SERIAL PRIMARY KEY,
    city VARCHAR(50),
    address VARCHAR(200)
)
""".strip(),
}

# Базовые шаблоны пар (диалект, варианты вопроса, sql)
BASE_SAMPLES = [
    # ClickHouse: базовые агрегации и категории (еще добавил сортировки, лимиты, HAVING)
    (
        "clickhouse",
        [
            "Покажи топ-3 категории товаров по общей выручке",
            "Какие 3 категории принесли больше всего выручки?",
            "Выведи три лидирующие категории по сумме продаж",
        ],
        "SELECT category, sum(revenue) AS total_revenue FROM sales_fact GROUP BY category ORDER BY total_revenue DESC LIMIT 3",
    ),
    (
        "clickhouse",
        [
            "Какая общая выручка по категории Обувь?",
            "Сколько всего заработали на категории Обувь?",
            "Посчитай суммарную выручку по товарам категории Обувь",
        ],
        "SELECT sum(revenue) AS total_revenue FROM sales_fact WHERE category = 'Обувь'",
    ),
    (
        "clickhouse",
        [
            "Сколько всего единиц товаров продано по каждому SKU?",
            "Посчитай общее количество проданных штук по каждому артикулу SKU",
            "Выведи суммарный объём продаж в штуках по SKU и названию товара",
        ],
        "SELECT sku, product_name, sum(quantity) AS total_units FROM sales_fact GROUP BY sku, product_name ORDER BY total_units DESC",
    ),
    (
        "clickhouse",
        [
            "Какой средний чек или средняя выручка по категориям?",
            "Посчитай среднюю выручку на строку продаж по каждой категории",
            "Выведи средний revenue по категориям товаров",
        ],
        "SELECT category, avg(revenue) AS avg_revenue FROM sales_fact GROUP BY category ORDER BY avg_revenue DESC",
    ),
    (
        "clickhouse",
        [
            "Покажи категории, где общая выручка больше 100000",
            "Какие категории набрали свыше 100000 по выручке?",
            "Выведи категории с суммарной выручкой больше 100000",
        ],
        "SELECT category, sum(revenue) AS total_revenue FROM sales_fact GROUP BY category HAVING total_revenue > 100000 ORDER BY total_revenue DESC",
    ),
    (
        "clickhouse",
        [
            "Посчитай количество уникальных заказов в таблице продаж",
            "Сколько уникальных order_id было в продажах?",
            "Узнай число уникальных заказов по данным продаж",
        ],
        "SELECT uniqExact(order_id) AS unique_orders FROM sales_fact",
    ),
    (
        "clickhouse",
        [
            "Сколько уникальных заказов содержат тег хит_продаж?",
            "Посчитай число уникальных заказов с тегом хит_продаж",
            "В скольких уникальных заказах встречался тег хит_продаж?",
        ],
        "SELECT uniqExact(order_id) AS orders_count FROM sales_fact WHERE has(tags, 'хит_продаж')",
    ),
    (
        "clickhouse",
        [
            "Покажи выручку по дням за последние 14 дней",
            "Выведи динамику выручки по датам за последние две недели",
            "Посчитай дневную выручку начиная с 14 дней назад",
        ],
        "SELECT sale_date, sum(revenue) AS daily_revenue FROM sales_fact WHERE sale_date >= today() - 14 GROUP BY sale_date ORDER BY sale_date",
    ),
    (
        "clickhouse",
        [
            "Покажи продажи за период с 2026-11-01 по 2026-11-20 по дням",
            "Посчитай выручку по дням в интервале с 1 по 20 ноября 2026 года",
            "Выведи дневную выручку с 2026-11-01 до 2026-11-20 включительно",
        ],
        "SELECT sale_date, sum(revenue) AS daily_revenue FROM sales_fact WHERE sale_date >= toDate('2026-11-01') AND sale_date <= toDate('2026-11-20') GROUP BY sale_date ORDER BY sale_date",
    ),

    # ClickHouse: массивы Array(String)
    (
        "clickhouse",
        [
            "Найди товары с тегом хит_продаж и посчитай их выручку по категориям",
            "Посчитай выручку по категориям только для позиций с тегом хит_продаж",
            "Какая выручка по категориям у товаров с тегом хит_продаж?",
        ],
        "SELECT category, sum(revenue) AS total_revenue FROM sales_fact WHERE has(tags, 'хит_продаж') GROUP BY category ORDER BY total_revenue DESC",
    ),
    (
        "clickhouse",
        [
            "Разверни теги товаров и покажи выручку по каждому тегу",
            "Посчитай выручку в разрезе каждого тега из массива tags",
            "Выведи суммарную выручку по всем тегам товаров",
        ],
        "SELECT tag, sum(revenue) AS total_revenue FROM sales_fact ARRAY JOIN tags AS tag GROUP BY tag ORDER BY total_revenue DESC",
    ),
    (
        "clickhouse",
        [
            "Сколько продаж было с тегом скидка_20%?",
            "Посчитай количество записей продаж с тегом скидка_20%",
            "Сколько раз встречался тег скидка_20% в продажах?",
        ],
        "SELECT count() AS sales_count FROM sales_fact WHERE has(tags, 'скидка_20%')",
    ),

    # PostgreSQL: пользователи и склады
    (
        "postgres",
        [
            "Сколько пользователей зарегистрировано в городе Москва?",
            "Посчитай число пользователей из Москвы",
            "Сколько покупателей указали город Москва при регистрации?",
        ],
        "SELECT count(*) AS users_count FROM users WHERE city = 'Москва'",
    ),
    (
        "postgres",
        [
            "Покажи список всех складов в городе Санкт-Петербург",
            "Выведи склады и их адреса в Санкт-Петербурге",
            "Какие склады находятся в городе Санкт-Петербург?",
        ],
        "SELECT warehouse_id, city, address FROM warehouses WHERE city = 'Санкт-Петербург'",
    ),
    (
        "postgres",
        [
            "Выведи 10 самых новых пользователей по дате регистрации",
            "Покажи 10 последних зарегистрировавшихся пользователей",
            "Дай топ-10 свежих пользователей по дате регистрации",
        ],
        "SELECT user_id, name, city, registration_date FROM users ORDER BY registration_date DESC LIMIT 10",
    ),
    (
        "postgres",
        [
            "Посчитай количество пользователей по каждому городу",
            "Сколько пользователей в каждом городе?",
            "Выведи распределение пользователей по городам",
        ],
        "SELECT city, count(*) AS users_count FROM users GROUP BY city ORDER BY users_count DESC",
    ),
    (
        "postgres",
        [
            "Сколько складов в каждом городе?",
            "Посчитай количество складов по городам",
            "Выведи число складов в разрезе городов",
        ],
        "SELECT city, count(*) AS warehouses_count FROM warehouses GROUP BY city ORDER BY warehouses_count DESC",
    ),

    # Hybrid: связи по user_id / warehouse_id и JOIN-сценарии
    (
        "hybrid",
        [
            "Какую выручку принесли продажи со склада с ID 1?",
            "Посчитай суммарную выручку по складу warehouse_id = 1",
            "Сколько заработал склад с идентификатором 1?",
        ],
        "SELECT warehouse_id, sum(revenue) AS total_revenue FROM sales_fact WHERE warehouse_id = 1 GROUP BY warehouse_id",
    ),
    (
        "hybrid",
        [
            "Покажи топ-5 пользователей по сумме покупок в ClickHouse",
            "Выведи 5 самых крупных покупателей по общей выручке",
            "Кто в топ-5 пользователей по сумме потраченных средств?",
        ],
        "SELECT user_id, sum(revenue) AS total_spent FROM sales_fact GROUP BY user_id ORDER BY total_spent DESC LIMIT 5",
    ),
    (
        "hybrid",
        [
            "Покажи выручку продаж по городам складов (JOIN sales_fact и warehouses)",
            "Посчитай суммарную выручку в разрезе городов складов по warehouse_id",
            "Сгруппируй выручку из sales_fact по городу склада из warehouses",
        ],
        "SELECT w.city, sum(s.revenue) AS total_revenue FROM sales_fact AS s JOIN warehouses AS w ON s.warehouse_id = w.warehouse_id GROUP BY w.city ORDER BY total_revenue DESC",
    ),
    (
        "hybrid",
        [
            "Покажи выручку продаж по городам покупателей (JOIN sales_fact и users)",
            "Посчитай сумму покупок в разрезе городов пользователей по user_id",
            "Сгруппируй выручку из sales_fact по городу покупателя из users",
        ],
        "SELECT u.city, sum(s.revenue) AS total_revenue FROM sales_fact AS s JOIN users AS u ON s.user_id = u.user_id GROUP BY u.city ORDER BY total_revenue DESC",
    ),
]

# Вариации формулировок для расширения датасета без потери смысла
PARAPHRASE_PREFIXES = [
    "",
    "Подскажи, пожалуйста: ",
    "Сформируй запрос для аналитики: ",
    "Нужна выгрузка — ",
]


def build_dataset(num_samples: int = 120, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    dataset = []

    for i in range(num_samples):
        dialect, question_variants, sql = BASE_SAMPLES[i % len(BASE_SAMPLES)]
        base_question = rng.choice(question_variants)
        prefix = rng.choice(PARAPHRASE_PREFIXES)
        full_question = (
            f"{prefix}{base_question[0].lower() + base_question[1:]}"
            if prefix
            else base_question
        )

        schema_key = dialect if dialect in SCHEMAS else "hybrid"
        system_prompt = (
            "Ты — аналитический SQL-ассистент. Генерируй только валидный SQL-запрос "
            "под указанный диалект и схему без лишних пояснений и markdown-оформления."
        )
        user_prompt = (
            f"Диалект: {dialect.upper()}\n"
            f"Схема:\n{SCHEMAS[schema_key]}\n\n"
            f"Вопрос: {full_question}"
        )

        # Формат messages совместим с chat_template Qwen 2.5 и SFT-тренерами
        dataset.append({
            "id": i + 1,
            "dialect": dialect,
            "question": full_question,
            "sql": sql,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": sql},
            ],
        })

    rng.shuffle(dataset)
    return dataset


def main() -> None:
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sft_train.jsonl"

    samples = build_dataset(num_samples=120)
    with output_path.open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Сгенерировано {len(samples)} примеров в {output_path}")


if __name__ == "__main__":
    main()