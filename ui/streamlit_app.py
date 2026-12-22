"""KnowMate 知伴 — 面向普通用户的知识库助手界面（iOS 浅色风格）。

设计要点：
- 色彩：纯白 #FFFFFF 卡片 + 冷灰 #F2F2F7 页面底色；系统蓝 #007AFF 为主要操作与选中态；
  语义色 绿 #34C759 / 橙 #FF9500 / 红 #FF3B30 只用于状态与危险操作。
- 排版：系统无衬线字体栈（SF Pro / PingFang SC / 微软雅黑），1px 分割线 #E5E5EA，圆角卡片 16px。
- 用户页面：对话 / 知识库 / 记忆。
- Trace（可观测性）只对开发者开放：URL 加 ?dev=1（或环境变量 KNOWMATE_DEV=1）才会出现「调试」页。
"""

import html
import os
import uuid
from pathlib import Path

import streamlit as st

from app.observability.tracer import list_traces, load_trace
from app.observability.viewer import aggregate_stats, render_tree
from app.runtime import build_runtime

USER_ID = "default"
MAX_UPLOAD_MB = 5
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

# --------------------------------------------------------------------------
# 全局样式（iOS 浅色系统风格）
# --------------------------------------------------------------------------
CSS = """
<style>
:root {
  --bg: #F2F2F7;
  --bg-soft: #F7F7FA;
  --card: #FFFFFF;
  --fill: #F2F2F7;
  --text: #1C1C1E;
  --text-2: #3A3A3C;
  --muted: #8E8E93;
  --separator: #E5E5EA;
  --separator-strong: #C7C7CC;
  --blue: #007AFF;
  --blue-soft: rgba(0, 122, 255, 0.10);
  --blue-pressed: #0062CC;
  --green: #34C759;
  --green-ink: #1E7B37;
  --green-soft: rgba(52, 199, 89, 0.12);
  --orange: #FF9500;
  --red: #FF3B30;
  --red-soft: rgba(255, 59, 48, 0.08);
  --shadow-card: 0 1px 2px rgba(0, 0, 0, 0.04), 0 6px 20px rgba(0, 0, 0, 0.04);
  --radius-card: 16px;
  --radius-ctl: 12px;
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ---------- 基础 ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
    "PingFang SC", "Microsoft YaHei", sans-serif;
  color: var(--text);
  -webkit-font-smoothing: antialiased;
}
.stApp { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu, footer {
  display: none !important;
}
/* 侧边栏折叠后的“展开”按钮在 toolbar 里，必须保持可见 */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {
  display: inline-flex !important;
  visibility: visible !important;
}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapseButton"] button {
  color: var(--muted);
}
.block-container {
  max-width: 940px;
  padding: 56px 32px 172px 32px;
}
h1, h2, h3 { letter-spacing: -0.01em; }

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"] {
  background: var(--card);
  border-right: 1px solid var(--separator);
  width: 276px !important;
  min-width: 276px !important;
}
[data-testid="stSidebar"] > div:first-child { width: 276px !important; }
[data-testid="stSidebarContent"] { padding: 16px 12px 16px 12px; }
[data-testid="stSidebarHeader"] { height: 40px; padding: 8px 8px 0 0; }

.ios-brand { display: flex; align-items: center; gap: 10px; padding: 4px 8px 20px 8px; }
.ios-appicon {
  width: 36px; height: 36px; flex: none;
  border-radius: 10px;
  background: linear-gradient(180deg, #0A84FF 0%, #007AFF 60%, #0066D6 100%);
  box-shadow: 0 2px 8px rgba(0, 122, 255, 0.30);
  display: flex; align-items: center; justify-content: center;
}
.ios-wordmark { font-size: 17px; font-weight: 600; line-height: 1.1; color: var(--text); letter-spacing: -0.01em; }
.ios-brand-sub { font-size: 12px; line-height: 1.4; color: var(--muted); margin-top: 1px; }

/* 导航：胶囊/圆角高亮 + 图标，隐藏原生 radio 圆点 */
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: 4px; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  display: flex; align-items: center;
  width: 100%; height: 40px;
  padding: 0 12px; margin: 0;
  border-radius: 10px;
  cursor: pointer;
  transition: background-color 140ms var(--ease);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: var(--bg); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {
  display: flex; align-items: center; gap: 10px;
  font-size: 15px; font-weight: 500; line-height: 1;
  color: var(--text-2); margin: 0;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] [data-testid="stIconMaterial"] {
  font-size: 20px; line-height: 1; color: var(--muted);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
  background: var(--blue-soft);
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {
  color: var(--blue); font-weight: 600;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] [data-testid="stIconMaterial"] {
  color: var(--blue);
}

.ios-side-foot {
  margin-top: 20px; padding: 14px 10px 0 10px;
  border-top: 1px solid var(--separator);
  font-size: 12px; line-height: 1.7; color: var(--muted);
}
.ios-side-status { display: flex; align-items: center; gap: 6px; color: var(--text-2); font-weight: 500; }
.ios-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--green); display: inline-block; flex: none;
  box-shadow: 0 0 0 3px var(--green-soft);
}

/* ---------- 页头 ---------- */
.ios-page-head { margin: 0 0 20px 0; }
.ios-title-row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 4px; }
.ios-page-head h1 {
  font-size: 28px; line-height: 1.2; font-weight: 700; letter-spacing: -0.02em;
  margin: 0; color: var(--text); text-wrap: balance;
}
.ios-subtitle { font-size: 14px; line-height: 1.6; color: var(--muted); margin: 0; }
.ios-badge {
  display: inline-flex; align-items: center; gap: 6px;
  height: 26px; padding: 0 10px;
  border-radius: 999px;
  background: var(--card); border: 1px solid var(--separator);
  font-size: 12px; color: var(--text-2); white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

/* ---------- 空状态 ---------- */
.ios-empty { max-width: 520px; margin: 56px auto 4px auto; text-align: center; }
.ios-empty-icon {
  width: 56px; height: 56px; margin: 0 auto 16px auto;
  border-radius: 16px; background: var(--blue-soft); color: var(--blue);
  display: flex; align-items: center; justify-content: center;
}
.ios-empty h2 {
  font-size: 22px; font-weight: 600; line-height: 1.35; margin: 0 0 8px 0;
  color: var(--text); text-wrap: balance;
}
.ios-empty p { font-size: 14px; line-height: 1.65; color: var(--muted); margin: 0 auto; max-width: 430px; }
.ios-hint { text-align: center; font-size: 12px; color: var(--muted); margin: 28px 0 8px 0; }

/* ---------- 对话消息 ---------- */
[data-testid="stChatMessage"] {
  background: var(--card);
  border: 1px solid var(--separator);
  border-radius: var(--radius-card);
  padding: 16px 20px;
  gap: 0;
  margin-bottom: 12px;
  box-shadow: var(--shadow-card);
}
/* 用户消息：蓝色气泡、靠右 */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--blue);
  border-color: var(--blue);
  width: fit-content;
  max-width: 78%;
  margin-left: auto;
  padding: 10px 16px;
  border-radius: 18px;
  box-shadow: none;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) span,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) p {
  color: #FFFFFF !important;
}
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"],
[data-testid="stChatMessage"] [data-testid^="chatAvatarIcon"] { display: none !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
  font-size: 15px; line-height: 1.62;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :first-child { margin-top: 0; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0; }
[data-testid="stMarkdownContainer"] code {
  background: var(--fill); border-radius: 6px; padding: 1px 5px; font-size: 13px;
}

/* 回答下方：知识库出处 / 已参考记忆 */
.ios-meta-block { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--separator); }
.ios-meta-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
.ios-chip-row { display: flex; flex-wrap: wrap; gap: 6px; }
.ios-chip {
  display: inline-flex; align-items: center; gap: 4px;
  height: 26px; padding: 0 9px;
  border-radius: 8px;
  background: var(--fill); border: 1px solid var(--separator);
  font-size: 12px; color: var(--text-2);
  font-variant-numeric: tabular-nums;
}
.ios-chip-idx { color: var(--blue); font-weight: 600; }
.ios-mem-chip {
  display: inline-flex; align-items: center; gap: 6px;
  min-height: 26px; padding: 3px 10px;
  border-radius: 8px;
  background: var(--blue-soft);
  font-size: 12px; color: var(--text-2);
}
.ios-mem-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--blue); flex: none; }
.ios-mem-tag { color: var(--blue); font-weight: 600; }
.ios-system { text-align: center; font-size: 12px; color: var(--muted); margin: 10px 0; }

/* ---------- 底部输入区 ---------- */
[data-testid="stBottom"] > div { background: var(--bg); }
[data-testid="stBottomBlockContainer"] { max-width: 940px; padding: 0 32px 18px 32px; }
[data-testid="stBottomBlockContainer"]::after {
  content: "回答只依据本地知识库与已记住的偏好 · 请以原文为准";
  display: block; text-align: center;
  font-size: 12px; line-height: 1.5; color: var(--muted);
  padding-top: 8px;
}
[data-testid="stChatInput"], [data-testid="stChatInputContainer"] {
  background: var(--card) !important;
  border: 1px solid var(--separator) !important;
  border-radius: 22px !important;
  box-shadow: var(--shadow-card) !important;
  padding: 6px 8px !important;
}
[data-testid="stChatInput"]:focus-within, [data-testid="stChatInputContainer"]:focus-within {
  border-color: var(--blue) !important;
  box-shadow: 0 0 0 3px var(--blue-soft) !important;
}
[data-testid="stChatInput"] textarea { font-size: 15px; line-height: 1.5; color: var(--text); }
[data-testid="stChatInputSubmitButton"] {
  background: var(--blue) !important;
  color: #FFFFFF !important;
  border-radius: 50% !important;
  width: 34px; height: 34px; min-height: 34px; padding: 0 !important;
  display: inline-flex; align-items: center; justify-content: center;
  transition: background-color 140ms var(--ease);
}
[data-testid="stChatInputSubmitButton"]:hover { background: var(--blue-pressed) !important; }
[data-testid="stChatInputSubmitButton"]:disabled { background: #C7C7CC !important; color: #FFFFFF !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: #FFFFFF !important; }

/* ---------- 按钮 ---------- */
.stButton > button, .stFormSubmitButton > button {
  border-radius: var(--radius-ctl);
  border: 1px solid var(--separator);
  background: var(--card);
  color: var(--text);
  font-size: 14px; font-weight: 500;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
  transition: background-color 140ms var(--ease), border-color 140ms var(--ease), color 140ms var(--ease);
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  background: var(--bg-soft); border-color: var(--separator-strong); color: var(--text);
}
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible {
  outline: none; border-color: var(--blue); box-shadow: 0 0 0 3px var(--blue-soft);
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primaryFormSubmit"] {
  background: var(--blue); border-color: var(--blue); color: #FFFFFF;
  box-shadow: 0 2px 8px rgba(0, 122, 255, 0.24);
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {
  background: var(--blue-pressed); border-color: var(--blue-pressed); color: #FFFFFF;
}
.stButton > button p, .stFormSubmitButton > button p { font-size: 14px; font-weight: 500; }
.stButton > button[kind="primary"] p,
.stFormSubmitButton > button[kind="primary"] p,
.stFormSubmitButton > button[kind="primaryFormSubmit"] p { color: #FFFFFF; }

/* 分组卡片：白底 + 16px 圆角 + 极细分割线 + 轻柔投影（所有卡片容器都带 st-key-card- 前缀） */
[class*="st-key-card-"] {
  background: var(--card) !important;
  border: 1px solid var(--separator) !important;
  border-radius: var(--radius-card) !important;
  box-shadow: var(--shadow-card);
}

/* 新建对话：蓝色文字按钮 */
[class*="st-key-new-chat"] button {
  background: transparent !important; border-color: transparent !important;
  box-shadow: none !important; color: var(--blue) !important; padding: 6px 10px !important;
}
[class*="st-key-new-chat"] button:hover { background: var(--blue-soft) !important; color: var(--blue) !important; }
[class*="st-key-new-chat"] button p { color: var(--blue) !important; }

/* 快捷提问芯片：胶囊形 */
[class*="st-key-sug-"] button {
  border-radius: 999px !important;
  background: var(--card) !important;
  border: 1px solid var(--separator) !important;
  color: var(--text) !important;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
  padding: 8px 14px !important;
  min-height: 40px;
}
[class*="st-key-sug-"] button:hover {
  background: var(--bg-soft) !important;
  border-color: var(--separator-strong) !important;
  color: var(--text) !important;
}

/* 删除按钮：克制的红色文字按钮 */
[class*="st-key-del-"] button {
  background: transparent !important; border-color: transparent !important;
  box-shadow: none !important; color: var(--red) !important;
}
[class*="st-key-del-"] button:hover { background: var(--red-soft) !important; color: var(--red) !important; }
[class*="st-key-del-"] button p { color: var(--red) !important; }

/* 清空全部记忆：危险实心按钮 + 禁用态 */
[class*="st-key-clear-mem"] button {
  background: var(--red) !important; border-color: var(--red) !important;
  color: #FFFFFF !important; box-shadow: none !important;
}
[class*="st-key-clear-mem"] button:hover { background: #E0342B !important; }
[class*="st-key-clear-mem"] button:disabled {
  background: var(--fill) !important; border-color: var(--separator) !important; color: #AEAEB2 !important;
}
[class*="st-key-clear-mem"] button p { color: inherit !important; }

/* ---------- 内容块 / 标签 / 辅助文字 ---------- */
.ios-card-title { font-size: 15px; font-weight: 600; color: var(--text); margin-bottom: 6px; }
.ios-helper { font-size: 12px; line-height: 1.6; color: var(--muted); }
.ios-banner {
  display: flex; align-items: center; gap: 8px;
  background: var(--green-soft); border: 1px solid rgba(52, 199, 89, 0.28);
  color: var(--green-ink);
  border-radius: var(--radius-ctl); padding: 10px 14px; font-size: 13px; margin-bottom: 16px;
}
.ios-banner-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); flex: none; }
.ios-empty-card {
  background: var(--card); border: 1px solid var(--separator);
  border-radius: var(--radius-card); padding: 24px;
  font-size: 14px; line-height: 1.65; color: var(--muted); margin-top: 16px;
}
.ios-section-title {
  font-size: 13px; font-weight: 600; color: var(--text-2);
  margin: 28px 0 8px 2px; display: flex; align-items: baseline; gap: 8px;
}
.ios-section-meta { font-size: 12px; font-weight: 400; color: var(--muted); font-variant-numeric: tabular-nums; }

.ios-doc { display: flex; flex-direction: column; gap: 2px; }
.ios-doc-name { font-size: 15px; font-weight: 500; color: var(--text); word-break: break-all; }
.ios-doc-meta { font-size: 12px; color: var(--muted); }
.ios-file-picked { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--text-2); }
.ios-file-name { font-weight: 500; color: var(--text); word-break: break-all; }
.ios-file-size { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.ios-error-text { font-size: 12px; color: var(--red); text-align: right; }
.ios-chunk {
  background: var(--bg-soft); border: 1px solid var(--separator);
  border-radius: 10px; padding: 10px 12px; margin-bottom: 8px;
}
.ios-chunk-head { font-size: 11px; color: var(--muted); font-weight: 500; margin-bottom: 4px; }
.ios-chunk-text {
  font-size: 13px; line-height: 1.65; color: var(--text-2);
  white-space: pre-wrap; word-break: break-word;
}

.ios-mem-row { display: flex; align-items: center; gap: 10px; flex-wrap: nowrap; }
.ios-tag {
  flex: none; display: inline-flex; align-items: center;
  height: 24px; padding: 0 9px;
  border-radius: 999px;
  background: var(--blue-soft); color: var(--blue);
  font-size: 12px; font-weight: 500;
}
.ios-mem-text { flex: 1 1 auto; min-width: 0; font-size: 14px; line-height: 1.55; color: var(--text); }
.ios-mem-meta { flex: none; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.ios-danger-title { font-size: 14px; font-weight: 600; color: var(--red); margin-bottom: 2px; }

/* 展开器 / 上传器 / 表单控件微调 */
[data-testid="stExpander"] {
  border: 1px solid var(--separator); border-radius: 12px; background: var(--bg-soft);
}
[data-testid="stExpander"] summary { font-size: 13px; color: var(--text-2); }
[data-testid="stExpander"] summary p { font-size: 13px; }
[data-testid="stFileUploaderDropzone"] {
  background: var(--bg-soft); border: 1px dashed var(--separator-strong);
  border-radius: var(--radius-ctl);
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--blue); }

/* ---------- 开发者调试页统计卡 ---------- */
.ios-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 20px; }
.ios-stat {
  background: var(--card); border: 1px solid var(--separator);
  border-radius: var(--radius-card); padding: 16px 18px;
  box-shadow: var(--shadow-card);
  display: flex; flex-direction: column; gap: 4px;
}
.ios-stat-label { font-size: 12px; color: var(--muted); }
.ios-stat-value {
  font-size: 28px; font-weight: 600; line-height: 1.1;
  color: var(--text); font-variant-numeric: tabular-nums;
}
.ios-stat-value.ios-alert { color: var(--red); }
.ios-stat-unit { font-size: 14px; font-weight: 400; color: var(--muted); margin-left: 2px; }
.ios-dev-note { font-size: 12px; color: var(--muted); margin-top: 8px; }

@media (max-width: 720px) {
  .block-container { padding: 56px 16px 172px 16px; }
  [data-testid="stBottomBlockContainer"] { padding: 0 16px 16px 16px; }
  .ios-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
"""

BRAND_HTML = """
<div class="ios-brand">
  <div class="ios-appicon">
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M7 4.5h7.6A2.4 2.4 0 0 1 17 6.9V20l-5-3.05L7 20V4.5Z" fill="#FFFFFF"/>
    </svg>
  </div>
  <div>
    <div class="ios-wordmark">KnowMate</div>
    <div class="ios-brand-sub">知伴 · 私人知识库</div>
  </div>
</div>
"""

EMPTY_ICON_SVG = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M21 12a8.5 8.5 0 0 1-8.5 8.5c-1.5 0-2.9-.4-4.1-1.1L3 21l1.6-4.9A8.5 8.5 0 1 1 21 12Z"/>
  <path d="M8.5 11.5h7M8.5 14.5h4.5"/>
</svg>
"""


# --------------------------------------------------------------------------
# 小组件
# --------------------------------------------------------------------------
def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ios-page-head"><h1>{html.escape(title)}</h1>'
        f'<p class="ios-subtitle">{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section_title(title: str, meta: str = "") -> None:
    meta_html = f'<span class="ios-section-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="ios-section-title"><span>{html.escape(title)}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_sources(citations: list[str]) -> None:
    """回答下方：知识库出处页签（文件名 + #片段号，去重）。"""
    seen: list[str] = []
    for ref in citations:
        if ref not in seen:
            seen.append(ref)
    if not seen:
        return
    chips = []
    for ref in seen:
        if "#" in ref:
            src, idx = ref.rsplit("#", 1)
        else:
            src, idx = ref, ""
        idx_html = f'<span class="ios-chip-idx">#{html.escape(idx)}</span>' if idx else ""
        chips.append(f'<span class="ios-chip"><span>{html.escape(src)}</span>{idx_html}</span>')
    st.markdown(
        f'<div class="ios-meta-block"><div class="ios-meta-label">知识库出处</div>'
        f'<div class="ios-chip-row">{"".join(chips)}</div></div>',
        unsafe_allow_html=True,
    )


def render_memories(memories: list[dict]) -> None:
    """回答下方：本轮回答参考到的长期记忆偏好。"""
    if not memories:
        return
    chips = []
    for m in memories:
        label = CATEGORY_LABELS.get(m.get("category", ""), m.get("category", ""))
        chips.append(
            f'<span class="ios-mem-chip"><span class="ios-mem-dot"></span>'
            f'<span class="ios-mem-tag">{html.escape(label)}</span>'
            f'<span>{html.escape(m.get("content", ""))}</span></span>'
        )
    st.markdown(
        f'<div class="ios-meta-block"><div class="ios-meta-label">已参考记忆</div>'
        f'<div class="ios-chip-row">{"".join(chips)}</div></div>',
        unsafe_allow_html=True,
    )


def ingest_uploaded(uploaded) -> object:
    """把上传的文件存到 data/uploads 并加入知识库（知识库页与对话页附件共用）。"""
    upload_dir = rt.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / Path(uploaded.name).name
    path.write_bytes(uploaded.getvalue())
    return rt.kb.ingest_file(path)


# --------------------------------------------------------------------------
# 运行时与导航
# --------------------------------------------------------------------------
@st.cache_resource
def get_rt():
    return build_runtime()


rt = get_rt()
st.markdown(CSS, unsafe_allow_html=True)

docs = rt.kb.list_docs()
doc_count = len(docs)
chunk_count = sum(d.chunks for d in docs)

dev_mode = st.query_params.get("dev") == "1" or os.environ.get("KNOWMATE_DEV") == "1"
NAV: dict[str, str] = {
    "chat": ":material/chat_bubble: 对话",
    "kb": ":material/menu_book: 知识库",
    "memory": ":material/psychology: 记忆",
}
if dev_mode:
    NAV["debug"] = ":material/terminal: 调试"
nav_keys = list(NAV.keys())
nav_labels = [NAV[k] for k in nav_keys]
key_by_label = {NAV[k]: k for k in nav_keys}
requested = st.query_params.get("page")
default_idx = nav_keys.index(requested) if requested in nav_keys else 0

with st.sidebar:
    st.markdown(BRAND_HTML, unsafe_allow_html=True)
    choice_label = st.radio("导航", nav_labels, index=default_idx, label_visibility="collapsed")
    page_key = key_by_label.get(choice_label, "chat")
    foot = (
        '<div class="ios-side-foot">'
        '<div class="ios-side-status"><span class="ios-dot"></span><span>知识库已就绪</span></div>'
        f'<div>{doc_count} 篇文档 · {chunk_count} 个片段</div>'
        '<div>仅依据本地知识库 · 数据保存在本机</div>'
        + ('<div>开发者模式已开启</div>' if dev_mode else "")
        + "</div>"
    )
    st.markdown(foot, unsafe_allow_html=True)


# ==========================================================================
# 对话页
# ==========================================================================
if page_key == "chat":
    # 会话状态初始化
    if "chat_log" not in st.session_state:
        st.session_state.chat_log = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = "web-" + uuid.uuid4().hex[:8]
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # 顶部标题栏：标题 + 状态徽章；右侧：参考记忆开关 + 新建对话
    head_col, toggle_col, new_col = st.columns([6.2, 1.8, 1.4], vertical_alignment="center")
    with head_col:
        st.markdown(
            '<div class="ios-page-head">'
            '<div class="ios-title-row"><h1>对话</h1>'
            f'<span class="ios-badge"><span class="ios-dot"></span>已就绪 · {doc_count} 篇文档 · {chunk_count} 个片段</span>'
            "</div>"
            '<p class="ios-subtitle">回答只依据你的知识库，并标注出处</p>'
            "</div>",
            unsafe_allow_html=True,
        )
    with toggle_col:
        st.toggle(
            "参考记忆",
            value=True,
            key="use_memory",
            help="开启：回答会参考已记住的偏好，对话后自动更新记忆；关闭：本轮不读取也不自动写入记忆",
        )
    with new_col:
        if st.button("新建对话", key="new-chat", use_container_width=True):
            st.session_state.chat_log = []
            st.session_state.session_id = "web-" + uuid.uuid4().hex[:8]
            st.session_state.pending_prompt = None
            st.rerun()

    # 底部输入框（内嵌附件上传：.md / .txt / .pdf，单文件 ≤ 5MB）
    submitted = st.chat_input(
        "提问，或让我帮你记点什么",
        accept_file="multiple",
        file_type=["md", "txt", "pdf"],
        max_upload_size=MAX_UPLOAD_MB,
    )
    typed_text, uploaded_files = "", []
    if submitted is not None:
        if isinstance(submitted, str):
            typed_text = submitted.strip()
        else:
            typed_text = (submitted.text or "").strip()
            uploaded_files = list(submitted.files or [])

    prompt = typed_text or st.session_state.pending_prompt
    if prompt or uploaded_files:
        st.session_state.pending_prompt = None

        # 1) 先处理附件：直接加入知识库
        for f in uploaded_files:
            try:
                info = ingest_uploaded(f)
                st.session_state.chat_log.append(
                    {"role": "system", "content": f"已添加到知识库：{info.source}（{info.chunks} 个片段）"}
                )
            except Exception:
                st.session_state.chat_log.append(
                    {"role": "system", "content": f"添加文档失败：{getattr(f, 'name', '文件')}"}
                )

        # 2) 再处理文字问题
        if prompt:
            use_memory = bool(st.session_state.get("use_memory", True))
            with st.spinner("正在查阅知识库…"):
                try:
                    res = rt.agent.run_turn(
                        USER_ID, st.session_state.session_id, prompt, use_memory=use_memory
                    )
                    answer, sources, memories = res.answer, res.citations, res.used_memories
                    meta = {
                        "trace_id": res.trace_id, "intent": res.intent,
                        "tools": res.tool_names, "guards": res.guards_triggered,
                    }
                except Exception:
                    res, answer, sources, memories, meta = (
                        None, "出了点问题，这次没能完成回答，请稍后再试。", [], [], {},
                    )
            st.session_state.chat_log.append({"role": "user", "content": prompt})
            st.session_state.chat_log.append({
                "role": "assistant", "content": answer,
                "sources": sources, "memories": memories, "meta": meta,
            })
        st.rerun()

    # 空状态：精简引导 + 3 个快捷提问/指令芯片
    if not st.session_state.chat_log:
        st.markdown(
            '<div class="ios-empty">'
            f'<div class="ios-empty-icon">{EMPTY_ICON_SVG}</div>'
            "<h2>从你的知识库开始提问</h2>"
            "<p>KnowMate 只依据你笔记里的内容回答，并标出每句话的出处；聊过之后，它会记住你的偏好。</p>"
            "</div>"
            '<div class="ios-hint">试试这些</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="sug-row"):
            cols = st.columns(3, gap="small")
            for idx, question in enumerate(SUGGESTIONS):
                if cols[idx].button(question, key=f"sug-{idx}", use_container_width=True):
                    st.session_state.pending_prompt = question
                    st.rerun()
    else:
        for msg in st.session_state.chat_log:
            if msg["role"] == "system":
                st.markdown(f'<div class="ios-system">{html.escape(msg["content"])}</div>', unsafe_allow_html=True)
                continue
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("sources"):
                        render_sources(msg["sources"])
                    if msg.get("memories"):
                        render_memories(msg["memories"])
                    meta = msg.get("meta") or {}
                    if dev_mode and meta.get("trace_id"):
                        with st.expander("开发者查看 · trace"):
                            st.caption(
                                f"trace `{meta['trace_id']}` · 意图 `{meta['intent']}` · "
                                f"工具 `{meta['tools']}` · 守卫 `{meta['guards']}`"
                            )


# ==========================================================================
# 知识库页
# ==========================================================================
elif page_key == "kb":
    page_header("知识库", "上传笔记，回答时会查阅并标注出处")

    flash = st.session_state.pop("kb_flash", None)
    if flash:
        st.markdown(
            f'<div class="ios-banner"><span class="ios-banner-dot"></span>{html.escape(flash)}</div>',
            unsafe_allow_html=True,
        )

    # 上传卡片
    with st.container(border=True, key="card-upload"):
        st.markdown('<div class="ios-card-title">上传文档</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "拖拽文件到这里，或点击选择文件",
            type=["md", "txt", "pdf"],
            label_visibility="collapsed",
        )
        st.markdown(
            f'<div class="ios-helper">支持 .md、.txt、.pdf · 单个文件不超过 {MAX_UPLOAD_MB} MB · 同名文件会覆盖旧版本</div>',
            unsafe_allow_html=True,
        )
        if uploaded is not None:
            size_mb = len(uploaded.getvalue()) / (1024 * 1024)
            c1, c2 = st.columns([5, 2], vertical_alignment="center")
            c1.markdown(
                f'<div class="ios-file-picked"><span class="ios-file-name">{html.escape(uploaded.name)}</span>'
                f'<span class="ios-file-size">{size_mb:.2f} MB</span></div>',
                unsafe_allow_html=True,
            )
            if size_mb > MAX_UPLOAD_MB:
                c2.markdown(f'<div class="ios-error-text">超过 {MAX_UPLOAD_MB} MB 上限</div>', unsafe_allow_html=True)
            elif c2.button("添加到知识库", type="primary", key="ingest-btn", use_container_width=True):
                info = ingest_uploaded(uploaded)
                st.session_state.kb_flash = f"已添加 {info.source}（{info.chunks} 个片段）"
                st.rerun()

    # 文档列表
    if not docs:
        st.markdown(
            '<div class="ios-empty-card">还没有文档。上传第一篇笔记，或先用示例知识库试跑。</div>',
            unsafe_allow_html=True,
        )
    else:
        section_title("文档", f"{doc_count} 篇 · {chunk_count} 个片段")
        for d in docs:
            with st.container(border=True, key=f"card-doc-{d.doc_id}"):
                c1, c2 = st.columns([8, 1.3], vertical_alignment="center")
                meta_line = "内容较短，整篇为 1 个片段" if d.chunks == 1 else f"{d.chunks} 个片段"
                c1.markdown(
                    f'<div class="ios-doc"><div class="ios-doc-name">{html.escape(d.source)}</div>'
                    f'<div class="ios-doc-meta">{meta_line}</div></div>',
                    unsafe_allow_html=True,
                )
                if c2.button("删除", key=f"del-doc-{d.doc_id}", type="tertiary", use_container_width=True):
                    rt.kb.delete_doc(d.doc_id)
                    st.rerun()
                with st.expander(f"查看片段（{d.chunks}）"):
                    chunks = rt.kb.get_doc_chunks(d.doc_id)
                    if not chunks:
                        st.markdown('<div class="ios-helper">片段内容暂不可用</div>', unsafe_allow_html=True)
                    for i, text in enumerate(chunks):
                        preview = text if len(text) <= 400 else text[:400] + "…"
                        st.markdown(
                            f'<div class="ios-chunk"><div class="ios-chunk-head">片段 #{i}</div>'
                            f'<div class="ios-chunk-text">{html.escape(preview)}</div></div>',
                            unsafe_allow_html=True,
                        )


# ==========================================================================
# 记忆页
# ==========================================================================
elif page_key == "memory":
    page_header("记忆", "KnowMate 在对话里记住的关于你的事，可随时删除")
    mems = rt.memory.list(USER_ID)

    if not mems:
        st.markdown(
            '<div class="ios-empty-card">还没有记忆。告诉它你的偏好（例如“记住我看数据喜欢用表格对比”），或手动添加一条。</div>',
            unsafe_allow_html=True,
        )
    else:
        section_title("已记住", f"{len(mems)} 条")
        for m in mems:
            with st.container(border=True, key=f"card-mem-{m.id}"):
                c1, c2 = st.columns([8, 1.2], vertical_alignment="center")
                label = CATEGORY_LABELS.get(m.category, m.category)
                c1.markdown(
                    f'<div class="ios-mem-row"><span class="ios-tag">{html.escape(label)}</span>'
                    f'<span class="ios-mem-text">{html.escape(m.content)}</span>'
                    f'<span class="ios-mem-meta">重要度 {m.importance}/5</span></div>',
                    unsafe_allow_html=True,
                )
                if c2.button("删除", key=f"del-mem-{m.id}", type="tertiary", use_container_width=True):
                    rt.memory.delete(m.id)
                    st.rerun()

    # 手动添加一条记忆（直接可见的表单卡片）
    section_title("添加记忆")
    with st.container(border=True, key="card-add-memory"):
        with st.form("add-memory", clear_on_submit=True, border=False):
            content = st.text_input("内容", placeholder="例如：我看数据喜欢用表格对比")
            c1, c2 = st.columns([3, 2])
            category = c1.selectbox(
                "类型", list(CATEGORY_LABELS), format_func=lambda k: CATEGORY_LABELS[k]
            )
            importance = c2.slider("重要度", 1, 5, 3, help="1 最不重要，5 最重要；低于 2 的记忆不会被保存")
            if st.form_submit_button("保存记忆", type="primary"):
                if not content.strip():
                    st.warning("内容不能为空")
                elif importance < 2:
                    st.warning("重要度低于 2 的记忆不会被保存，请选择 2 及以上")
                else:
                    rt.memory.add(USER_ID, content, category, importance)
                    st.rerun()

    # 清空全部记忆：二次确认
    if mems:
        section_title("危险操作")
        with st.container(border=True, key="card-danger"):
            st.markdown(
                '<div class="ios-danger-title">清空全部记忆</div>'
                '<div class="ios-helper">删除后不可恢复，KnowMate 将不再记得你的偏好、兴趣、目标和相关事实。</div>',
                unsafe_allow_html=True,
            )
            confirm = st.checkbox("我确认清空全部记忆", key="confirm-clear")
            if st.button("清空全部记忆", key="clear-mem", disabled=not confirm):
                rt.memory.clear(USER_ID)
                st.rerun()


# ==========================================================================
# 调试页（仅开发者模式 ?dev=1）
# ==========================================================================
elif page_key == "debug":
    page_header("调试", "仅开发者模式可见，普通用户看不到这个页面")
    stats = aggregate_stats(rt.settings.traces_dir)
    if stats.get("traces", 0) == 0:
        st.markdown(
            '<div class="ios-empty-card">还没有记录。先在对话页问一个问题。</div>',
            unsafe_allow_html=True,
        )
    else:
        loops = stats.get("loop_events", 0)
        loop_cls = " ios-alert" if loops else ""
        st.markdown(
            f"""
<div class="ios-stats">
  <div class="ios-stat"><span class="ios-stat-label">对话数</span><span class="ios-stat-value">{stats['traces']}</span></div>
  <div class="ios-stat"><span class="ios-stat-label">平均延迟</span><span class="ios-stat-value">{stats['avg_duration_ms'] / 1000:.1f}<span class="ios-stat-unit">s</span></span></div>
  <div class="ios-stat"><span class="ios-stat-label">平均工具调用</span><span class="ios-stat-value">{stats['avg_tool_calls']}</span></div>
  <div class="ios-stat"><span class="ios-stat-label">循环事件</span><span class="ios-stat-value{loop_cls}">{loops}</span></div>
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
        '<div class="ios-dev-note">命令行：python -m app.observability.viewer --last ｜ --stats</div>',
        unsafe_allow_html=True,
    )
