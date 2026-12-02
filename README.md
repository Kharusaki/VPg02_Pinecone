# VPg02 Pinecone

Автономный мини-проект для тестирования работы индексов Pinecone. Состоит из 3 частей:

- `pine.py` — клиент Pinecone (подключение, запись, чтение, поиск, удаление векторов).
- `bot.py` — Telegram-бот на aiogram, отвечает на вопросы по базе Pinecone.
- `fulfillment.py` — CLI-скрипт для генерации фактов/утверждений для базы знаний через GPT-4o mini (ProxyAPI), создания дампа и загрузки векторов в Pinecone.

## Структура

```text
.
├── bot.py              # Telegram-бот (aiogram)
├── config.py           # Загрузка настроек из .env / окружения
├── fulfillment.py      # CLI: generate / ingest / run / search
├── llm.py              # Работа с ProxyAPI (chat + embeddings)
├── pine.py             # Клиент Pinecone
├── requirements.txt
├── .env.example
├── .env                # Локальные ключи (не коммитить)
└── data/
    └── facts.json      # Дамп фактов (создаётся автоматически)
```

## Установка

1. Создайте и активируйте виртуальное окружение (рекомендуется).
2. Установите зависимости:

```bash
pip install -r requirements.txt
```

3. Скопируйте `.env.example` в `.env` (если `.env` ещё не настроен) и заполните ключи:

```env
PINECONE_API_KEY=...
PINECONE_INDEX=zerotest
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
PINECONE_DIMENSION=1536

TELEGRAM_BOT_TOKEN=...
PROXYAPI_KEY=...
PROXYAPI_BASE_URL=https://api.proxyapi.ru/openai/v1

CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

> `PINECONE_INDEX` по умолчанию — `zerotest`. Индекс создаётся автоматически, если его нет.

## 1) Клиент Pinecone (`pine.py`)

Класс `PineconeClient` предоставляет методы:

- `ensure_index()` — проверить/создать индекс.
- `upsert_vectors(vectors, namespace="")` — запись/обновление векторов.
- `fetch_vectors(ids, namespace="")` — чтение векторов по ID.
- `query_vectors(vector, top_k=5, ...)` — поиск похожих векторов.
- `delete_vectors(ids=None, delete_all=False, ...)` — удаление векторов.
- `describe_index_stats()` — статистика индекса.

Формат вектора для `upsert_vectors`:

```python
{
    "id": "1",
    "values": [0.01, 0.02, ...],
    "metadata": {"text": "Исходная фраза", "ordinal": 1}
}
```

## 2) CLI генерации и загрузки (`fulfillment.py`)

### Генерация дампа фактов/утверждений

```bash
python fulfillment.py generate --topic "Машинное обучение" --count 10 --out data/facts.json
```

Создаёт JSON-дамп с фактами/утверждениями для базы знаний.

### Загрузка дампа в Pinecone

```bash
python fulfillment.py ingest --file data/facts.json
```

Для каждой записи из дампа скрипт:

- создаёт `id`, равный порядковому номеру записи в списке (`1`, `2`, ...);
- записывает сам факт/утверждение в `metadata.text`;
- получает вектор через функцию эмбеддинга (`get_embedding` в `llm.py`);
- отправляет векторы в Pinecone (индекс `zerotest` по умолчанию).

### Генерация + загрузка одной командой

```bash
python fulfillment.py run --topic "Python асинхронность" --count 10 --out data/facts.json
```

### Семантический поиск (для проверки)

```bash
python fulfillment.py search --query "Что такое event loop?" --top-k 5
```

### Статистика индекса

```bash
python fulfillment.py stats
```

Команда выводит найденные ID, score и тексты из Pinecone.

## 3) Telegram-бот (`bot.py`)

Запуск:

```bash
python bot.py
```

Возможности:

- обычное текстовое сообщение — бот ищет релевантные фрагменты в Pinecone и отвечает с опорой на контекст;
- `/search <запрос>` — показывает найденные ID, score и тексты;
- `/start`, `/help` — справка.

## Проверка сценария "Поиск по смыслу"

После загрузки данных (`run` или `generate`+`ingest`) выполните 3–5 уникальных запросов:

```bash
python fulfillment.py search --query "..." --top-k 5
python fulfillment.py search --query "..." --top-k 5
python fulfillment.py search --query "..." --top-k 5
```

Для каждого запроса проверьте:

- какие `ID` вернул Pinecone;
- какие `Text` (метаданные) соответствуют этим ID;
- насколько результаты релевантны запросу по смыслу.

Аналогичную проверку можно сделать в Telegram через `/search <запрос>`.

## Примечания

- Для эмбеддингов и генерации используется OpenAI-compatible ProxyAPI (`PROXYAPI_BASE_URL`, `PROXYAPI_KEY`).
- Размерность эмбеддинга должна совпадать с размерностью индекса Pinecone (`PINECONE_DIMENSION`, по умолчанию 1536 для `text-embedding-3-small`).
- `.env` содержит секреты и не должен попадать в git.