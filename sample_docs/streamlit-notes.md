# Streamlit 笔记

## 运行模型

用纯 Python 写交互页面。每次交互时，脚本都会从上到下重新执行一遍。

## 常用组件

- `st.chat_message` 和 `st.chat_input`：做聊天界面。
- `st.session_state`：跨多次重跑保存会话状态（如聊天记录）。
- `st.cache_resource`：缓存全局资源，比如模型客户端、数据库连接，避免每次重跑都重新创建。
- `st.sidebar`：侧边栏。
- `st.file_uploader`：文件上传。

## 建议

把业务逻辑放在独立模块里，Streamlit 页面只做展示和调用，方便测试和复用。
