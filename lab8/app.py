import os
import time
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent_engine import build_agent_graph

load_dotenv()

st.set_page_config(page_title="AI Agent & FinOps Lab 8", page_icon="🤖", layout="wide")
st.title("Автономний AI-Агент (LangGraph, HITL та FinOps)")
st.caption("Лабораторна робота № 8: Цикли ReAct, відмовостійкість та аудит обчислювальних витрат")

env_key = os.getenv("GROQ_API_KEY", "")

with st.sidebar:
    st.header("Налаштування системи")
    groq_key = st.text_input("Groq API Key:", value=env_key, type="password")

    selected_model = st.selectbox(
        "Оберіть модель LLM (Model Routing):",
        ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
    )

    st.markdown("---")
    st.subheader("Тарифи API (FinOps, $ / 1М токенів)")
    default_in = 0.33 if "120b" in selected_model else 0.17
    default_out = 0.71 if "120b" in selected_model else 0.36
    cost_input = st.number_input("Вхідні токени (Prompt):", value=default_in, format="%.2f")
    cost_output = st.number_input("Вихідні токени (Output):", value=default_out, format="%.2f")

    if st.button("Очистити сесію / Новий діалог"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.agent_graph = None
        st.session_state.is_paused = False
        st.rerun()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "agent_graph" not in st.session_state or st.session_state.get("current_model") != selected_model:
    active_init_key = groq_key or env_key
    if active_init_key:
        st.session_state.agent_graph = build_agent_graph(active_init_key, selected_model)
    st.session_state.current_model = selected_model

config = {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 12}


def run_graph_until_interrupt_or_end(graph, input_data, cfg):
    """Виконує граф, автоматично пропускаючи безпечні інструменти,
    але зупиняючись перед критичним записом у реєстр (HITL)."""
    events = list(graph.stream(input_data, cfg, stream_mode="values"))
    while True:
        snapshot = graph.get_state(cfg)
        if not snapshot.next:
            break
        last_msg = snapshot.values["messages"][-1]
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            tool_name = last_msg.tool_calls[0]["name"]
            if tool_name == "register_official_request":
                return snapshot, True
            else:
                events.extend(list(graph.stream(None, cfg, stream_mode="values")))
        else:
            break
    return graph.get_state(cfg), False


user_query = st.text_input("Введіть завдання для агента:")

if st.button("Виконати завдання", type="primary"):
    active_key = groq_key or env_key
    if not active_key:
        st.error("Введіть Groq API Key у бічному меню або у файлі .env!")
    elif not user_query.strip():
        st.warning("Введіть текст запиту.")
    else:
        st.session_state.agent_graph = build_agent_graph(active_key, selected_model)
        st.session_state.thread_id = str(uuid.uuid4())
        config["configurable"]["thread_id"] = st.session_state.thread_id
        t0 = time.time()
        with st.spinner("Агент аналізує задачу та викликає інструменти..."):
            try:
                snapshot, is_paused = run_graph_until_interrupt_or_end(
                    st.session_state.agent_graph,
                    {"messages": [HumanMessage(content=user_query)]},
                    config,
                )
                st.session_state.last_latency = round(time.time() - t0, 2)
                st.session_state.is_paused = is_paused
            except Exception as e:
                st.error(f"Помилка виконання графа: {str(e)}")

if st.session_state.get("agent_graph"):
    snapshot = st.session_state.agent_graph.get_state(config)
    if snapshot and snapshot.values:
        messages = snapshot.values.get("messages", [])

        if st.session_state.get("is_paused") and snapshot.next:
            last_msg = messages[-1]
            tool_call = last_msg.tool_calls[0]
            st.warning(
                f"⚠️ **Контроль людини (HITL):** Агент підготував запис до офіційного реєстру:\n\n"
                f"```json\n{tool_call['args']}\n```"
            )
            col_ok, col_cancel = st.columns([2, 8])
            with col_ok:
                if st.button("Підтвердити запис"):
                    t_res = time.time()
                    snapshot, is_paused = run_graph_until_interrupt_or_end(
                        st.session_state.agent_graph, None, config
                    )
                    st.session_state.last_latency = round(
                        st.session_state.get("last_latency", 0.0) + (time.time() - t_res), 2
                    )
                    st.session_state.is_paused = False
                    st.rerun()

        if not snapshot.next and messages:
            col_res, col_trace = st.columns([6, 4])
            with col_res:
                st.subheader("Фінальна відповідь агента:")
                final_answer = messages[-1].content
                st.markdown(final_answer)

                prompt_tokens = 0
                completion_tokens = 0
                steps_count = 0
                for m in messages:
                    if isinstance(m, AIMessage):
                        steps_count += 1
                        if hasattr(m, "usage_metadata") and m.usage_metadata:
                            prompt_tokens += m.usage_metadata.get("input_tokens", 0)
                            completion_tokens += m.usage_metadata.get("output_tokens", 0)

                total_cost = ((prompt_tokens * cost_input) + (completion_tokens * cost_output)) / 1_000_000
                st.info(
                    f"⏱️ **Латентність:** {st.session_state.get('last_latency', 0)} с | "
                    f"🔄 **Ітерацій LLM:** {steps_count} | "
                    f"🪙 **Реальні токени:** {prompt_tokens + completion_tokens} "
                    f"(In: {prompt_tokens}, Out: {completion_tokens}) | "
                    f"💵 **Вартість:** ${total_cost:.6f}"
                )

            with col_trace:
                st.subheader("Трасування кроків (ReAct Trace):")
                step_num = 1
                for m in messages:
                    if isinstance(m, AIMessage):
                        if m.content:
                            st.caption(f"💭 **Thought / крок #{step_num}:** {m.content[:240]}")
                        if hasattr(m, "tool_calls") and m.tool_calls:
                            for tc in m.tool_calls:
                                with st.expander(f"Крок #{step_num}: Виклик `{tc['name']}`", expanded=True):
                                    st.write(f"**Аргументи:** `{tc['args']}`")
                        step_num += 1
                    elif isinstance(m, ToolMessage):
                        st.caption(f"👁️ **Observation `{m.name}`:** {m.content[:220]}...")
