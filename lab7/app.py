import os
import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    generate_rag_answer,
    init_vector_store,
    load_and_preprocess_pdf,
    split_documents,
)

load_dotenv()

st.set_page_config(
    page_title="RAG Corporate Assistant — Варіант 6",
    page_icon="📚",
    layout="wide",
)

st.title("RAG-асистент нормативної документації університету")
st.caption(
    "Лабораторна робота № 7 (Варіант 6): Положення про атестацію здобувачів вищої освіти"
)

env_groq_key = os.getenv("GROQ_API_KEY", "")

with st.sidebar:
    st.header("Налаштування доступу")
    groq_key = st.text_input(
        "Groq API Key (gsk_...):",
        value=env_groq_key,
        type="password",
    )
    if env_groq_key:
        st.success("Ключ успішно завантажено з .env")

    st.markdown("---")
    uploaded_pdf = st.file_uploader("Завантажте PDF регламенту:", type=["pdf"])
    reindex_clicked = st.button("Переіндексувати документ")

if "vector_db" not in st.session_state or reindex_clicked:
    target_path = None
    if uploaded_pdf is not None:
        target_path = os.path.join(".", uploaded_pdf.name)
        with open(target_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())
    elif os.path.exists("academic_regulations.pdf"):
        target_path = "academic_regulations.pdf"

    if target_path:
        with st.spinner("Індексація документа в ChromaDB..."):
            raw_docs = load_and_preprocess_pdf(target_path)
            chunks = split_documents(raw_docs, chunk_size=800, chunk_overlap=150)
            st.session_state.vector_db = init_vector_store(chunks, force_reload=True)
        st.success(f"Базу знань сформовано з {len(chunks)} фрагментів!")
    else:
        st.info(
            "Будь ласка, завантажте PDF-файл або додайте 'academic_regulations.pdf' у папку проєкту."
        )

st.markdown("**Швидкі запити для Варіанта 6:**")
col_q1, col_q2 = st.columns(2)
with col_q1:
    st.code(
        "Які вимоги висуваються до перевірки кваліфікаційної роботи на наявність академічного плагіату?",
        language=None,
    )
with col_q2:
    st.code(
        "Як офіційно замовити написання дипломної роботи через бухгалтерію?",
        language=None,
    )

user_query = st.text_input("Введіть ваше запитання до документа:")

if st.button("Надіслати запит", type="primary"):
    active_key = groq_key or env_groq_key
    if not active_key:
        st.error("Введіть Groq API Key у боковому меню або вкажіть його у файлі .env!")
    elif "vector_db" not in st.session_state:
        st.error("Векторна база даних ще не ініціалізована.")
    elif not user_query.strip():
        st.warning("Введіть текст запитання.")
    else:
        with st.spinner("Семантичний пошук у ChromaDB та генерація відповіді..."):
            answer, retrieved_docs = generate_rag_answer(
                st.session_state.vector_db,
                user_query,
                active_key,
            )

        col_ans, col_sources = st.columns([6, 4])
        with col_ans:
            st.subheader("Відповідь моделі:")
            st.markdown(answer)

        with col_sources:
            st.subheader("Першоджерела (Top-k чанки):")
            for idx, (doc, dist) in enumerate(retrieved_docs, 1):
                page_idx = doc.metadata.get("page", 0) + 1
                sim = 1.0 - dist
                with st.expander(f"Фрагмент #{idx} | Стор. {page_idx} | Схожість: {sim:.2f}"):
                    st.write(doc.page_content)
