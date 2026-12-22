"""KnowMate 知伴 — 面向普通用户的知识库助手界面。

用户页面：对话 / 知识库 / 记忆。
Trace（可观测性）只对开发者开放：URL 加 ?dev=1（或设置环境变量 KNOWMATE_DEV=1）。

设计方向（unslop）：纸感、克制、可靠。
暖纸色中性色 + 赭橙强调色（c2410c），书签品牌标记，页签式来源标签。
"""

import html
import os

import streamlit as st

from app.observability.tracer import list_traces, load_trace
from app.observability.viewer import aggregate_stats, render_tree
from app.runtime import build_runtime

USER_ID = "default"
CATEGORY_LABELS = {
    "preference": "偏好",
    "interest": "兴趣",
    "goal": "目标",
    "fact": "事实",
}
SUGGESTIONS = [
    "RAG 包含哪几个阶段？",
    "我每天大概什么时间学习？",
    "记住我看数据喜欢用表格对比",
]

st.set_page_config(
    page_title="KnowMate 知伴",
    page_icon=":material/bookmark:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root {
  --km-bg: #f7f4ee;
  --km-side: #f1ece3;
  --km-card: #fdfbf7;
  --km-raised: #efe9df;
  --km-text: #1f1b16;
  --km-text-2: #5e554a;
  --km-muted: #7b7266;
  --km-line: rgba(31, 27, 22, 0.08);
  --km-line-strong: rgba(31, 27, 22, 0.14);
  --km-accent: #c2410c;
  --km-accent-ink: #9a3412;
  --km-accent-soft: rgba(194, 65, 12, 0.10);
  --km-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: "Noto Sans SC", "Source Han Sans SC", "Microsoft YaHei UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
  color: var(--km-text);
}
.stApp { background: var(--km-bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu, footer { display: none !important; }
/* 侧边栏折叠后的“展开”按钮在 stToolbar 里，必须保持可见 */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {
  display: inline-flex !important;
  visibility: visible !important;
}
[data-testid="stExpandSidebarButton"] button { color: var(--km-text-2); }
.block-container {
  max-width: 960px;
  padding: 56px 32px 128px 32px;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--km-side);
  border-right: 1px solid var(--km-line);
  width: 268px !important;
  min-width: 268px !important;
}
[data-testid="stSidebar"] > div:first-child { width: 268px !important; }
[data-testid="stSidebarContent"] { padding: 20px 16px 16px 16px; }
[data-testid="stSidebarHeader"] { height: 44px; padding: 8px 8px 0 0; }

.km-brand { display: flex; align-items: center; gap: 10px; padding: 4px 8px 20px 8px; }
.km-brand svg { flex: none; display: block; }
.km-brand-text { display: flex; flex-direction: column; gap: 2px; }
.km-wordmark { font-size: 17px; font-weight: 600; line-height: 1; color: var(--km-text); letter-spacing: -0.01em; }
.km-brand-sub { font-size: 12px; line-height: 1.3; color: var(--km-muted); }

[data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: 4px; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  display: flex;
  align-items: center;
  width: 100%;
  height: 36px;
  padding: 0 12px;
  margin: 0;
  border-radius: 8px;
  border: 1px solid transparent;
  background: transparent;
  cursor: pointer;
  transition: background-color 140ms var(--km-ease), border-color 140ms var(--km-ease);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: var(--km-raised); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {
  font-size: 14px;
  font-weight: 500;
  line-height: 1;
  color: var(--km-text-2);
  margin: 0;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: var(--km-card);
  border-color: var(--km-line);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8), inset 2px 0 0 var(--km-accent);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p { color: var(--km-text); }

.km-side-foot {
  margin-top: 24px;
  padding: 16px 8px 0 8px;
  border-top: 1px solid var(--km-line);
  font-size: 12px;
  line-height: 1.7;
  color: var(--km-muted);
}

/* ---------- page head ---------- */
.km-head { margin: 0 0 24px 0; }
.km-head h1 {
  font-size: 28px;
  line-height: 1.25;
  font-weight: 600;
  letter-spacing: -0.01em;
  margin: 0 0 4px 0;
  color: var(--km-text);
  text-wrap: balance;
}
.km-head p { font-size: 14px; line-height: 1.6; color: var(--km-text-2); margin: 0; }

/* ---------- chat ---------- */
.km-intro {
  background: var(--km-card);
  border: 1px solid var(--km-line);
  border-radius: 12px;
  padding: 24px 24px 20px 24px;
  margin-bottom: 16px;
}
.km-intro h2 {
  font-size: 20px;
  line-height: 1.4;
  font-weight: 600;
  margin: 0 0 8px 0;
  color: var(--km-text);
  text-wrap: balance;
}
.km-intro p { font-size: 14px; line-height: 1.7; color: var(--km-text-2); margin: 0; max-width: 560px; }
.km-hint { font-size: 12px; color: var(--km-muted); margin: 20px 0 8px 0; }

[data-testid="stChatMessage"] {
  background: var(--km-card);
  border: 1px solid var(--km-line);
  border-radius: 12px;
  padding: 16px 20px;
  gap: 0;
  margin-bottom: 12px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--km-raised);
  border-color: transparent;
  width: fit-content;
  max-width: 78%;
  margin-left: auto;
  padding: 10px 16px;
}
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"],
[data-testid="stChatMessage"] [data-testid^="chatAvatarIcon"] {
  display: none !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
  font-size: 15px;
  line-height: 1.7;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :first-child { margin-top: 0; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0; }

.km-sources {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--km-line);
}
.km-sources-label { font-size: 12px; color: var(--km-muted); margin-right: 2px; }
.km-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  height: 24px;
  padding: 0 8px;
  border-radius: 6px;
  border: 1px solid var(--km-line);
  background: var(--km-raised);
  font-size: 12px;
  line-height: 1;
  color: var(--km-text-2);
  font-variant-numeric: tabular-nums;
}
.km-chip-idx { color: var(--km-accent-ink); font-weight: 500; }

[data-testid="stBottom"] > div { background: var(--km-bg); }
[data-testid="stBottomBlockContainer"] { max-width: 960px; padding: 0 32px 24px 32px; }
[data-testid="stChatInput"],
[data-testid="stChatInputContainer"] {
  background: var(--km-card) !important;
  border: 1px solid var(--km-line-strong) !important;
  border-radius: 12px !important;
}
[data-testid="stChatInput"]:focus-within,
[data-testid="stChatInputContainer"]:focus-within {
  border-color: var(--km-accent) !important;
  box-shadow: 0 0 0 3px var(--km-accent-soft);
}
[data-testid="stChatInput"] textarea { font-size: 15px; line-height: 1.6; color: var(--km-text); }
[data-testid="stChatInputSubmitButton"] { color: var(--km-accent-ink) !important; }

/* ---------- buttons / widgets ---------- */
.stButton > button, .stFormSubmitButton > button {
  border-radius: 10px;
  border: 1px solid var(--km-line);
  background: var(--km-card);
  color: var(--km-text);
  font-size: 14px;
  font-weight: 500;
  box-shadow: none;
  transition: background-color 140ms var(--km-ease), border-color 140ms var(--km-ease);
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  background: var(--km-raised);
  border-color: var(--km-line-strong);
  color: var(--km-text);
}
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible {
  outline: none;
  border-color: var(--km-accent);
  box-shadow: 0 0 0 3px var(--km-accent-soft);
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: var(--km-accent);
  border-color: var(--km-accent);
  color: #fffaf5;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: #a8370a;
  border-color: #a8370a;
  color: #fffaf5;
}
.stButton > button p { font-size: 14px; font-weight: 500; }

[data-testid="stExpander"] {
  border: 1px solid var(--km-line);
  border-radius: 10px;
  background: transparent;
}
[data-testid="stExpander"] summary { font-size: 14px; color: var(--km-text-2); }
[data-testid="stExpander"] summary p { font-size: 14px; }

/* ---------- lists: docs & memories ---------- */
.km-section {
  display: flex;
  align-items: baseline;
  gap: 8px;
  margin: 28px 0 8px 0;
}
.km-section-title { font-size: 14px; font-weight: 600; color: var(--km-text); }
.km-section-meta { font-size: 12px; color: var(--km-muted); font-variant-numeric: tabular-nums; }

.km-doc-row, .km-mem { display: flex; align-items: center; gap: 10px; min-height: 24px; flex-wrap: nowrap; }
.km-doc-name { font-size: 14px; font-weight: 500; color: var(--km-text); }
.km-doc-meta { font-size: 12px; color: var(--km-muted); font-variant-numeric: tabular-nums; }
.km-mem-tag {
  display: inline-flex;
  align-items: center;
  flex: none;
  height: 22px;
  padding: 0 8px;
  border-radius: 6px;
  background: var(--km-raised);
  border: 1px solid var(--km-line);
  font-size: 12px;
  color: var(--km-text-2);
}
.km-mem-text { flex: 1 1 auto; min-width: 0; font-size: 14px; line-height: 1.6; color: var(--km-text); }
.km-mem-meta { flex: none; font-size: 12px; color: var(--km-muted); font-variant-numeric: tabular-nums; }

.km-empty {
  background: var(--km-card);
  border: 1px dashed var(--km-line-strong);
  border-radius: 12px;
  padding: 24px;
  font-size: 14px;
  line-height: 1.7;
  color: var(--km-text-2);
}

/* ---------- dev stats ---------- */
.km-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 24px; }
.km-stat {
  background: var(--km-card);
  border: 1px solid var(--km-line);
  border-radius: 12px;
  padding: 16px 20px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.km-stat-label { font-size: 12px; color: var(--km-muted); }
.km-stat-value {
  font-size: 28px;
  font-weight: 500;
  line-height: 1.1;
  color: var(--km-text);
  font-variant-numeric: tabular-nums;
}
.km-stat-value.km-alert { color: var(--km-accent-ink); }
.km-stat-unit { font-size: 14px; color: var(--km-muted); margin-left: 2px; }
.km-dev-note { font-size: 12px; color: var(--km-muted); margin-top: 8px; }

@media (max-width: 720px) {
  .block-container { padding: 56px 16px 120px 16px; }
  .km-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
"""

BRAND_HTML = """
<div class="km-brand">
  <svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">
    <rect x="1" y="1" width="26" height="26" rx="7" fill="#c2410c"/>
    <path d="M9 7.5h8.2a1.8 1.8 0 0 1 1.8 1.8V21l-5.5-3.2L9 21V7.5Z" fill="#fdfbf7"/>
  </svg>
  <div class="km-brand-text">
    <span class="km-wordmark">KnowMate</span>
    <span class="km-brand-sub">知伴 · 私人知识库</span>
  </div>
</div>
"""


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="km-head"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, meta: str = "") -> None:
    meta_html = f'<span class="km-section-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="km-section"><span class="km-section-title">{html.escape(title)}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_sources(citations: list[str]) -> None:
    seen: list[str] = []
    for ref in citations:
        if ref not in seen:
            seen.append(ref)
    chips = []
    for ref in seen:
        if "#" in ref:
            src, idx = ref.rsplit("#", 1)
        else:
            src, idx = ref, ""
        idx_html = f'<span class="km-chip-idx">#{html.escape(idx)}</span>' if idx else ""
        chips.append(f'<span class="km-chip"><span class="km-chip-src">{html.escape(src)}</span>{idx_html}</span>')
    st.markdown(
        f'<div class="km-sources"><span class="km-sources-label">来源</span>{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_rt():
    return build_runtime()


rt = get_rt()
st.markdown(CSS, unsafe_allow_html=True)

dev_mode = st.query_params.get("dev") == "1" or os.environ.get("KNOWMATE_DEV") == "1"
user_pages = ["对话", "知识库", "记忆"]
pages = user_pages + (["调试"] if dev_mode else [])
requested = st.query_params.get("page")
default_index = pages.index(requested) if requested in pages else 0

with st.sidebar:
    st.markdown(BRAND_HTML, unsafe_allow_html=True)
    page = st.radio("导航", pages, index=default_index, label_visibility="collapsed")
    foot = "回答只依据你的知识库<br>数据保存在本机"
    if dev_mode:
        foot += "<br>开发者模式已开启"
    st.markdown(f'<div class="km-side-foot">{foot}</div>', unsafe_allow_html=True)


# ============ 对话 ============
if page == "对话":
    page_header("对话", "回答只依据你的知识库，并标注出处")
    if "chat_log" not in st.session_state:
        st.session_state.chat_log = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = "web-default"
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    typed = st.chat_input("提问，或让我帮你记点什么")
    prompt = typed or st.session_state.pending_prompt
    if prompt:
        st.session_state.pending_prompt = None
        with st.spinner("正在查阅知识库…"):
            try:
                res = rt.agent.run_turn(USER_ID, st.session_state.session_id, prompt)
                answer, sources = res.answer, res.citations
                meta = {
                    "trace_id": res.trace_id, "intent": res.intent,
                    "tools": res.tool_names, "guards": res.guards_triggered,
                }
            except Exception:
                res, answer, sources = None, "出了点问题，这次没能完成回答。请稍后再试。", []
                meta = {}
        st.session_state.chat_log.append({"role": "user", "content": prompt})
        st.session_state.chat_log.append({
            "role": "assistant", "content": answer, "sources": sources, "meta": meta,
        })

    if not st.session_state.chat_log:
        st.markdown(
            """
<div class="km-intro">
  <h2>把笔记放进来，从一个问题开始</h2>
  <p>KnowMate 只依据你知识库里的内容回答，并标出每一句话的出处；聊过之后，它会记住你的偏好，在下次回答里自然用上。</p>
</div>
<div class="km-hint">可以这样开始</div>
""",
            unsafe_allow_html=True,
        )
        cols = st.columns(3, gap="small")
        for col, question in zip(cols, SUGGESTIONS):
            if col.button(question, key=f"sug-{question}", use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()
    else:
        for msg in st.session_state.chat_log:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("sources"):
                        render_sources(msg["sources"])
                    meta = msg.get("meta") or {}
                    if dev_mode and meta.get("trace_id"):
                        with st.expander("开发者查看 · trace"):
                            st.caption(
                                f"trace `{meta['trace_id']}` · 意图 `{meta['intent']}` · "
                                f"工具 `{meta['tools']}` · 守卫 `{meta['guards']}`"
                            )

# ============ 知识库 ============
elif page == "知识库":
    page_header("知识库", "上传笔记，回答时会查阅并标注出处")
    with st.container(border=True):
        uploaded = st.file_uploader("上传文档（.md / .txt / .pdf）", type=["md", "txt", "pdf"])
        if uploaded is not None and st.button("添加到知识库", type="primary", key="ingest-btn"):
            upload_dir = rt.settings.data_dir / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            path = upload_dir / uploaded.name
            path.write_bytes(uploaded.read())
            info = rt.kb.ingest_file(path)
            st.success(f"已添加 {info.source}，切分为 {info.chunks} 个片段")

    docs = rt.kb.list_docs()
    if not docs:
        st.markdown(
            '<div class="km-empty">还没有文档。上传第一篇笔记，或先用示例知识库试跑。</div>',
            unsafe_allow_html=True,
        )
    else:
        total_chunks = sum(d.chunks for d in docs)
        section_header("文档", f"{len(docs)} 篇 · {total_chunks} 个片段")
        for d in docs:
            with st.container(border=True):
                c1, c2 = st.columns([6, 1], vertical_alignment="center")
                c1.markdown(
                    f'<div class="km-doc-row"><span class="km-doc-name">{html.escape(d.source)}</span>'
                    f'<span class="km-doc-meta">{d.chunks} 个片段</span></div>',
                    unsafe_allow_html=True,
                )
                if c2.button("删除", key=f"del-doc-{d.doc_id}", use_container_width=True):
                    rt.kb.delete_doc(d.doc_id)
                    st.rerun()

# ============ 记忆 ============
elif page == "记忆":
    page_header("记忆", "KnowMate 在对话里记住的关于你的事，可随时删除")
    mems = rt.memory.list(USER_ID)
    if not mems:
        st.markdown(
            '<div class="km-empty">还没有记忆。聊天时告诉它你的偏好，或手动添加一条，这里就会出现记录。</div>',
            unsafe_allow_html=True,
        )
    else:
        section_header("已记住", f"{len(mems)} 条")
        for m in mems:
            with st.container(border=True):
                c1, c2 = st.columns([8, 1], vertical_alignment="center")
                label = CATEGORY_LABELS.get(m.category, m.category)
                c1.markdown(
                    f'<div class="km-mem"><span class="km-mem-tag">{html.escape(label)}</span>'
                    f'<span class="km-mem-text">{html.escape(m.content)}</span>'
                    f'<span class="km-mem-meta">重要度 {m.importance}</span></div>',
                    unsafe_allow_html=True,
                )
                if c2.button("删除", key=f"del-mem-{m.id}", use_container_width=True):
                    rt.memory.delete(m.id)
                    st.rerun()

    with st.expander("手动添加一条记忆"):
        with st.form("add-memory", clear_on_submit=True):
            content = st.text_input("内容", placeholder="例如：我看数据喜欢用表格对比")
            c1, c2 = st.columns([3, 2])
            category = c1.selectbox(
                "类别", list(CATEGORY_LABELS), format_func=lambda k: CATEGORY_LABELS[k]
            )
            importance = c2.slider("重要度", 1, 5, 3)
            if st.form_submit_button("添加"):
                if content.strip():
                    rt.memory.add(USER_ID, content, category, importance)
                    st.rerun()
                else:
                    st.warning("内容不能为空")

    if mems:
        with st.expander("清空全部记忆"):
            confirm = st.checkbox("我确认清空全部记忆")
            if st.button("清空", disabled=not confirm, key="clear-mem"):
                rt.memory.clear(USER_ID)
                st.rerun()

# ============ 调试（仅开发者模式） ============
elif page == "调试":
    page_header("调试", "仅开发者模式可见，普通用户看不到这个页面")
    stats = aggregate_stats(rt.settings.traces_dir)
    if stats.get("traces", 0) == 0:
        st.markdown('<div class="km-empty">还没有记录。先在对话页问一个问题。</div>', unsafe_allow_html=True)
    else:
        loops = stats.get("loop_events", 0)
        loop_cls = " km-alert" if loops else ""
        st.markdown(
            f"""
<div class="km-stats">
  <div class="km-stat"><span class="km-stat-label">对话数</span><span class="km-stat-value">{stats['traces']}</span></div>
  <div class="km-stat"><span class="km-stat-label">平均延迟</span><span class="km-stat-value">{stats['avg_duration_ms'] / 1000:.1f}<span class="km-stat-unit">s</span></span></div>
  <div class="km-stat"><span class="km-stat-label">平均工具调用</span><span class="km-stat-value">{stats['avg_tool_calls']}</span></div>
  <div class="km-stat"><span class="km-stat-label">循环事件</span><span class="km-stat-value{loop_cls}">{loops}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )
        items = list_traces(rt.settings.traces_dir)
        trace_id = st.selectbox("选择一次对话", [i["trace_id"] for i in items])
        spans = load_trace(rt.settings.traces_dir, trace_id)
        st.code(render_tree(spans), language="text")
        with st.expander("原始 JSON"):
            st.json(spans)
    st.markdown(
        '<div class="km-dev-note">命令行：python -m app.observability.viewer --last ｜ --stats</div>',
        unsafe_allow_html=True,
    )
