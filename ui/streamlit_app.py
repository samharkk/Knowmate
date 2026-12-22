import streamlit as st

from app.observability.tracer import list_traces, load_trace
from app.observability.viewer import aggregate_stats, render_tree
from app.runtime import build_runtime

st.set_page_config(page_title="KnowMate 知伴", layout="wide")


@st.cache_resource
def get_rt():
    return build_runtime()


rt = get_rt()

with st.sidebar:
    st.title("KnowMate 知伴")
    page = st.radio("页面", ["聊天", "知识库", "记忆", "Trace"])
    user_id = st.text_input("用户 ID", value="default")

if page == "聊天":
    st.header("聊天")
    if "session_id" not in st.session_state:
        st.session_state.session_id = "web-default"
    if "chat_log" not in st.session_state:
        st.session_state.chat_log = []
    for role, content in st.session_state.chat_log:
        with st.chat_message(role):
            st.markdown(content)
    if prompt := st.chat_input("问我关于你知识库的问题…"):
        st.session_state.chat_log.append(("user", prompt))
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("思考中…"):
                res = rt.agent.run_turn(user_id, st.session_state.session_id, prompt)
            st.markdown(res.answer)
            with st.expander("引用 / Trace / 守卫"):
                st.write("引用：", res.citations)
                st.write("意图：", res.intent, "工具：", res.tool_names)
                st.write("守卫触发：", res.guards_triggered)
                st.code(f"python -m app.observability.viewer --trace {res.trace_id}", language="bash")
        st.session_state.chat_log.append(("assistant", res.answer))

elif page == "知识库":
    st.header("知识库")
    uploaded = st.file_uploader("上传文档（.md / .txt / .pdf）", type=["md", "txt", "pdf"])
    if uploaded is not None and st.button("入库"):
        upload_dir = rt.settings.data_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / uploaded.name
        path.write_bytes(uploaded.read())
        info = rt.kb.ingest_file(path)
        st.success(f"已入库 {info.source}，共 {info.chunks} 个片段")
    docs = rt.kb.list_docs()
    st.write(f"共 {len(docs)} 篇文档")
    for d in docs:
        col1, col2 = st.columns([4, 1])
        col1.write(f"{d.source}（{d.chunks} 个片段）")
        if col2.button("删除", key=f"del-doc-{d.doc_id}"):
            rt.kb.delete_doc(d.doc_id)
            st.rerun()

elif page == "记忆":
    st.header("长期记忆")
    with st.form("add-memory"):
        content = st.text_input("新记忆内容")
        category = st.selectbox("类别", ["preference", "interest", "goal", "fact"])
        importance = st.slider("重要度", 1, 5, 3)
        if st.form_submit_button("添加") and content.strip():
            rt.memory.add(user_id, content, category, importance)
            st.rerun()
    mems = rt.memory.list(user_id)
    if not mems:
        st.info("暂无记忆")
    for m in mems:
        col1, col2 = st.columns([5, 1])
        col1.write(f"[{m.category}] {m.content}（重要度 {m.importance}）")
        if col2.button("删除", key=f"del-mem-{m.id}"):
            rt.memory.delete(m.id)
            st.rerun()
    if mems and st.button("清空全部记忆"):
        rt.memory.clear(user_id)
        st.rerun()

elif page == "Trace":
    st.header("Trace 查看")
    st.subheader("聚合统计")
    st.json(aggregate_stats(rt.settings.traces_dir))
    items = list_traces(rt.settings.traces_dir)
    if not items:
        st.info("暂无 trace")
    else:
        trace_id = st.selectbox("选择 Trace", [i["trace_id"] for i in items])
        spans = load_trace(rt.settings.traces_dir, trace_id)
        st.code(render_tree(spans), language="text")
        with st.expander("原始 JSON"):
            st.json(spans)
