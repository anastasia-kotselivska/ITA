import json
import os
import re
import time
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
import requests

load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db_storage"
REGISTRY_FILE = "./requests_registry.json"

# Локальний резервний кеш курсів на випадок збою АРІ НБУ (Fallback)
FALLBACK_RATES = {"USD": 41.50, "EUR": 45.10, "PLN": 10.35}


@tool
def search_academic_regulations(query: str) -> str:
    """Виконує семантичний пошук у нормативних документах університету (ChromaDB) та повертає релевантні фрагменти з номерами сторінок."""
    if not os.path.exists(CHROMA_PERSIST_DIR):
        return "Помилка: сховище ChromaDB не знайдено."

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_db = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embedding_model,
    )
    docs = vector_db.similarity_search_with_score(query, k=3)

    results = [
        f"[Стор. {d.metadata.get('page', 0) + 1}]: {d.page_content.strip()}"
        for d, dist in docs
        if (1.0 - dist) >= 0.50
    ]
    return "\n---\n".join(results) if results else "Релевантних положень не знайдено."


@tool
def get_live_currency_rate(currency_code: str, simulate_failure: bool = False) -> str:
    """Повертає актуальний курс валюти від НБУ. Підтримує патерни Retry (2 спроби) та Fallback.
    Параметр simulate_failure: якщо True — імітує збій мережі для тестування відмовостійкості."""
    clean_code = currency_code.strip().upper()
    url = f"https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?valcode={clean_code}&json"

    if not simulate_failure:
        for attempt in range(2):
            try:
                resp = requests.get(url, timeout=5)
                resp.raise_for_status()
                data = resp.json()
                if data and isinstance(data, list) and "rate" in data[0]:
                    rate = float(data[0]["rate"])
                    ex_date = data[0].get("exchangedate", "")
                    return f"Курс {clean_code} до UAH (НБУ, {ex_date}): {rate:.4f} грн"
            except Exception:
                if attempt == 0:
                    time.sleep(1)

    fallback_rate = FALLBACK_RATES.get(clean_code)
    if fallback_rate is not None:
        return f"[FALLBACK CACHE] Курс {clean_code} до UAH: {fallback_rate:.2f} грн (резервний кеш)"
    return f"[FALLBACK CACHE] Валюту '{clean_code}' не знайдено у резервному кеші."


@tool
def safe_calculator(expression: str) -> str:
    """Виконує точні математичні розрахунки (+, -, *, /, **, дужки)."""
    cleaned = expression.strip()
    if not re.fullmatch(r"[0-9+\-*/().\s**]+", cleaned):
        return "Помилка: вираз містить недопустимі символи."
    try:
        result = eval(cleaned, {"__builtins__": None}, {})
        return f"Результат обчислення '{cleaned}' = {result}"
    except Exception as exc:
        return f"Помилка обчислення: {exc}"


@tool
def register_official_request(applicant: str, topic: str, summary: str) -> str:
    """Реєструє офіційну заявку або фінансовий розрахунок у локальному реєстрі університету (JSON).
    Викликається ЛИШЕ тоді, коли користувач прямо просить зафіксувати/зареєструвати звернення."""
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "applicant": applicant,
        "topic": topic,
        "summary": summary,
    }
    data = []
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    data.append(record)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return f"Заявку успішно зареєстровано у файлі {REGISTRY_FILE} (Запис #{len(data)})."


# ==================== ІНІЦІАЛІЗАЦІЯ ГРАФА LANGGRAPH ====================
def build_agent_graph(groq_api_key: str, model_name: str = "openai/gpt-oss-120b"):
    llm = ChatGroq(model=model_name, api_key=groq_api_key, temperature=0.0)
    tools = [
        search_academic_regulations,
        get_live_currency_rate,
        safe_calculator,
        register_official_request,
    ]
    system_prompt = (
        "Ти — автономний інтелектуальний асистент університету.\n"
        "1. Для правил і норм використовуй 'search_academic_regulations' із зазначенням сторінки.\n"
        "2. Для курсів валют використовуй 'get_live_currency_rate'.\n"
        "3. Усі обчислення виконуй виключно через 'safe_calculator'.\n"
        "4. Якщо користувач просить зареєструвати заявку чи звіт — викликай 'register_official_request'.\n"
        "5. Якщо запит не стосується університетської тематики, курсів валют чи розрахунків за ним — "
        "не викликай зайвих інструментів і дай чітку регламентну відмову.\n"
        "6. Коротко аргументуй кожен крок та обов'язково вказуй джерела / сторінки."
    )
    memory = MemorySaver()
    graph = create_react_agent(
        llm,
        tools=tools,
        prompt=system_prompt,
        checkpointer=memory,
        interrupt_before=["tools"],
    )
    return graph