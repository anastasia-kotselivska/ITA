import os
import shutil
import warnings
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()

CHROMA_PERSIST_DIR = "./chroma_db_storage"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"

VARIANT_6_IN_DOMAIN_QUERY = (
    "Які вимоги висуваються до перевірки кваліфікаційної роботи на наявність академічного плагіату?"
)


def load_and_preprocess_pdf(pdf_path: str):
    """Зчитування PDF-файлу та первинне очищення від повторюваних колонтитулів."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Файл '{pdf_path}' не знайдено!")

    loader = PyPDFLoader(pdf_path)
    raw_docs = loader.load()

    header_pattern = (
        "ЕЛЕКТРОННИЙ ФОНД ЛОКАЛЬНИХ НОРМАТИВНО-ПРАВОВИХ ДОКУМЕНТІВ "
        "КАРПАТСЬКОГО НАЦІОНАЛЬНОГО УНІВЕРСИТЕТУ ІМЕНІ ВАСИЛЯ СТЕФАНИКА"
    )

    for doc in raw_docs:
        text = " ".join(doc.page_content.split())
        text = text.replace(header_pattern, "")
        doc.page_content = " ".join(text.split()).strip()

    return raw_docs


def split_documents(raw_docs, chunk_size: int = 800, chunk_overlap: int = 150):
    """Фрагментація очищених документів на смислові чанки."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return text_splitter.split_documents(raw_docs)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Ініціалізація моделі ембеддінгів із нормалізацією векторів."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def init_vector_store(chunks, force_reload: bool = False):
    """Ініціалізація або завантаження постійного сховища ChromaDB з косинусною метрикою."""
    embedding_model = get_embedding_model()

    if os.path.exists(CHROMA_PERSIST_DIR) and not force_reload:
        print("[+] Завантаження існуючої векторної бази з диска...")
        return Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedding_model,
        )

    if force_reload and os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR)

    print(f"[*] Генерація ембеддінгів для {len(chunks)} фрагментів та запис у ChromaDB...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"[√] Базу збережено у '{CHROMA_PERSIST_DIR}'.")
    return vector_db


def deduplicate_results(raw_results, top_k: int = 5):
    """Відсіювання семантично/текстово ідентичних фрагментів після overlap."""
    unique_docs = []
    seen_texts = set()

    for doc, dist in raw_results:
        normalized_content = " ".join(doc.page_content.split())
        if normalized_content not in seen_texts:
            seen_texts.add(normalized_content)
            unique_docs.append((doc, dist))
            if len(unique_docs) == top_k:
                break

    return unique_docs


def generate_rag_answer(
    vector_db,
    user_query: str,
    groq_api_key: str,
    top_k: int = 5,
    model_name: str = DEFAULT_GROQ_MODEL,
):
    """Семантичний пошук у ChromaDB та генерація відповіді з прив'язкою до сторінок."""
    client = Groq(api_key=groq_api_key)

    raw_results = vector_db.similarity_search_with_score(user_query, k=top_k * 2)
    unique_docs = deduplicate_results(raw_results, top_k=top_k)

    context_blocks = []
    for doc, dist in unique_docs:
        page_num = doc.metadata.get("page", 0) + 1
        sim = 1.0 - dist
        context_blocks.append(
            f"[Сторінка {page_num} | Схожість: {sim:.2f}]:\n{doc.page_content.strip()}"
        )

    augmented_context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Ти - офіційний AI-консультант університету з питань нормативної бази.\n"
        "Твоє завдання — відповідати на запитання користувача СТРОГО на основі наданого контексту.\n\n"
        "ПРАВИЛА:\n"
        "1. Якщо в контексті НЕМАЄ прямої або непрямої відповіді, категорично заборонено вигадувати факти. "
        'Поверни точну фразу: "У наданому нормативному документі інформація з цього питання відсутня."\n'
        "2. Якщо в контексті є відповідні положення чи правила, сформулюй їх чітко у вигляді списку "
        "і обов'язково вкажи сторінку, наприклад: (Стор. 8).\n"
        "3. Відповідай виключно українською мовою в академічно-діловому стилі."
    )

    user_prompt = (
        f"=== КОНТЕКСТ З ДОКУМЕНТА ===\n{augmented_context}\n\n"
        f"=== ЗАПИТАННЯ КОРИСТУВАЧА ===\n{user_query}"
    )

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer = response.choices[0].message.content
    return answer, unique_docs


def run_chunking_experiment(pdf_path: str, query: str = VARIANT_6_IN_DOMAIN_QUERY) -> pd.DataFrame:
    """Порівняння конфігурацій A, B, C, D з Таблиці 7.2 для варіанта 6."""
    raw_docs = load_and_preprocess_pdf(pdf_path)
    clean_text_len = sum(len(doc.page_content) for doc in raw_docs)
    embedding_model = get_embedding_model()

    configs = [
        ("A (Дрібні без перекриття)", 300, 0),
        ("B (Збалансовані - еталон)", 800, 150),
        ("C (Надмірне перекриття)", 800, 400),
        ("D (Монолітні блоки)", 2000, 200),
    ]

    rows = []
    for idx, (label, chunk_size, chunk_overlap) in enumerate(configs):
        chunks = split_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total_chunk_chars = sum(len(c.page_content) for c in chunks)
        rr_percent = ((total_chunk_chars - clean_text_len) / clean_text_len) * 100.0

        temp_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name=f"exp_variant6_{idx}",
            collection_metadata={"hnsw:space": "cosine"},
        )
        results = temp_store.similarity_search_with_score(query, k=1)
        best_sim = (1.0 - results[0][1]) if results else 0.0

        rows.append(
            {
                "Конфігурація": label,
                "Розмір чанку": chunk_size,
                "Overlap": chunk_overlap,
                "Кількість чанків (N)": len(chunks),
                "RR (%)": round(rr_percent, 2),
                "Max Similarity": round(best_sim, 4),
            }
        )

        # Очищення тимчасової колекції в пам'яті
        try:
            temp_store.delete_collection()
        except Exception:
            pass

    return pd.DataFrame(rows)


if __name__ == "__main__":
    pdf_file = "polozhennya-pro-atestaciyu-zdobuvachiv-vischoi-osviti-ta-robotu-ekzamenaciynikh-komisiy.pdf"

    # 1. Експеримент із конфігураціями A-D (Таблиця 7.2)
    df_results = run_chunking_experiment(pdf_file, VARIANT_6_IN_DOMAIN_QUERY)
    print("\n=== Зведена таблиця експерименту фрагментації (Варіант 6) ===")
    print(df_results.to_string(index=False))

    # 2. Побудова основного індексу (Конфігурація B: 800 / 150)
    docs = load_and_preprocess_pdf(pdf_file)
    b_chunks = split_documents(docs, chunk_size=800, chunk_overlap=150)
    init_vector_store(b_chunks, force_reload=True)