"""冒烟验证：真实调用 DeepSeek 与 SiliconFlow，确认关键 API 可用。

用法：.venv/Scripts/python.exe scripts/smoke_llm.py
需要 .env 中配置 DEEPSEEK_API_KEY 与 SILICONFLOW_API_KEY。
"""
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from app.config import get_settings
from app.llm import get_chat_model, get_embeddings


class SmokeRoute(BaseModel):
    intent: Literal["kb_question", "chitchat"]


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


def main() -> None:
    settings = get_settings()
    assert settings.deepseek_api_key, "请在 .env 中配置 DEEPSEEK_API_KEY"
    assert settings.siliconflow_api_key, "请在 .env 中配置 SILICONFLOW_API_KEY"
    llm = get_chat_model(settings)

    resp = llm.invoke([HumanMessage(content="用一句话解释什么是 RAG")])
    print("[1] chat ok:", str(resp.content)[:40])

    resp2 = llm.bind_tools([add]).invoke([HumanMessage(content="1+2 等于几？请用工具计算")])
    assert resp2.tool_calls, f"未触发工具调用: {resp2}"
    print("[2] tool_call ok:", resp2.tool_calls[0]["name"], resp2.tool_calls[0]["args"])

    routed = llm.with_structured_output(SmokeRoute, method="function_calling").invoke(
        [SystemMessage(content="判断用户意图是 kb_question 还是 chitchat"),
         HumanMessage(content="RAG 包含哪几个阶段？")]
    )
    assert routed.intent == "kb_question"
    print("[3] structured_output ok:", routed.model_dump())

    emb = get_embeddings(settings)
    vec = emb.embed_query("测试向量化")
    assert len(vec) > 0
    print("[4] embedding ok: dim =", len(vec))
    print("ALL OK")


if __name__ == "__main__":
    main()
