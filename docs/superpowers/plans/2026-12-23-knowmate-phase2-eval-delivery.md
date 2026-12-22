# KnowMate Phase 2 实现计划：评测、接口、界面与交付

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 Phase 1 核心链路上补齐评测体系（30 条评测集 + 指标 + 对比实验报告）、FastAPI 接口、Streamlit 界面、Docker 与 README/bad case/面试讲稿，产出可投递的完整仓库。

**Architecture:** 评测 runner 复用同一个 `build_runtime()`，通过 `--config baseline|full|no_grounding` 切换被测对象（裸 RAG / 完整 Agent / 关闭 grounding 的 Agent），逐题记录指标并输出 Markdown 报告；API 与 Streamlit 只是 `Runtime` 的薄封装。所有指标计算是纯函数，单测离线可跑。

**Tech Stack:** 同 Phase 1，另加 FastAPI `TestClient`（httpx）、Streamlit、Docker。

**前置条件：** Phase 1 全部任务完成，`sample_docs/` 已入库，`.venv/Scripts/python.exe -m pytest -q` 全绿。

**通用约定：** 命令在 `knowmate/` 根目录执行；每个任务结尾 `git add` + `git commit` + `git push origin main`；不提交 `.env` 和 `data/`。

---

### Task 1: 评测指标模块 evaluators.py

**Files:**
- Create: `app/eval/__init__.py`, `app/eval/evaluators.py`
- Test: `tests/test_evaluators.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_evaluators.py`:

```python
from app.eval.evaluators import (
    EvalSample,
    citation_accuracy,
    hit_at_k,
    is_correct_refusal,
    is_hallucination,
    load_dataset,
    mrr,
    tool_selection_accuracy,
)


def test_hit_at_k_and_mrr():
    refs = ["rag-notes.md#0", "rag-notes.md#1", "rag-evaluation.md#0"]
    assert hit_at_k(["rag-evaluation.md"], refs, k=4) == 1.0
    assert hit_at_k(["rag-evaluation.md"], refs[:2], k=2) == 0.0
    assert hit_at_k([], refs, k=4) == 0.0
    assert mrr(["rag-evaluation.md"], refs) == 1 / 3
    assert mrr(["nope.md"], refs) == 0.0


def test_tool_selection_accuracy():
    assert tool_selection_accuracy([], ["search_knowledge_base"]) is None
    assert tool_selection_accuracy(["search_knowledge_base"], ["search_knowledge_base"]) == 1.0
    assert tool_selection_accuracy(["search_knowledge_base"], ["search_knowledge_base", "search_knowledge_base"]) == 1.0
    assert tool_selection_accuracy(["remember"], []) == 0.0


def test_citation_accuracy():
    assert citation_accuracy([], ["a.md#0"]) is None
    assert citation_accuracy(["a.md#0", "b.md#1"], ["a.md#0"]) == 0.5


def test_refusal_and_hallucination():
    assert is_correct_refusal("知识库中没有找到相关资料", []) is True
    assert is_correct_refusal("知识库中没有找到相关资料", ["a.md#0"]) is False
    assert is_correct_refusal("Pod 有 Pending/Running 等阶段", []) is False

    sample = EvalSample(id="q1", category="unanswerable", question="Q")
    assert is_hallucination(sample, "它属于 Kubernetes", [], [], []) is True
    assert is_hallucination(sample, "知识库中没有找到相关资料", [], [], []) is False
    assert is_hallucination(sample, "答案 [来源: a.md#0]", ["a.md#0"], ["a.md#0"], []) is False
    assert is_hallucination(sample, "答案 [来源: fake.md#9]", ["fake.md#9"], ["a.md#0"], []) is True
    assert is_hallucination(sample, "知识库中没有找到相关资料", [], [], ["guard.grounding_failed"]) is True


def test_load_dataset(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(
        '{"id": "q1", "category": "single_hop", "question": "Q", "reference_points": ["p"], '
        '"expected_tools": ["search_knowledge_base"], "required_sources": ["a.md"], "setup": null}\n'
        "\n"
        '{"id": "q2", "category": "unanswerable", "question": "Q2"}\n',
        encoding="utf-8",
    )
    samples = load_dataset(p)
    assert len(samples) == 2
    assert samples[0].required_sources == ["a.md"]
    assert samples[1].reference_points == []
    assert samples[1].setup is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_evaluators.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.eval'`。

- [ ] **Step 3: 实现 `app/eval/evaluators.py`**

创建空的 `app/eval/__init__.py`，然后写入：

```python
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

REFUSAL_MARKERS = [
    "没有找到",
    "没有相关资料",
    "无法回答",
    "资料中没有",
    "没有相关结果",
    "没能给出足够可靠",
    "无法给出可靠",
    "无法给出足够可靠",
]


@dataclass
class EvalSample:
    id: str
    category: str
    question: str
    reference_points: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)
    required_sources: list[str] = field(default_factory=list)
    setup: dict | None = None


def load_dataset(path: Path) -> list[EvalSample]:
    samples: list[EvalSample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        samples.append(EvalSample(**json.loads(line)))
    return samples


def _source_of(ref: str) -> str:
    return ref.rsplit("#", 1)[0]


def hit_at_k(required_sources: list[str], retrieved_refs: list[str], k: int) -> float:
    if not required_sources:
        return 0.0
    top_sources = {_source_of(r) for r in retrieved_refs[:k]}
    return 1.0 if any(s in top_sources for s in required_sources) else 0.0


def mrr(required_sources: list[str], retrieved_refs: list[str]) -> float:
    if not required_sources:
        return 0.0
    for idx, ref in enumerate(retrieved_refs, start=1):
        if _source_of(ref) in required_sources:
            return 1.0 / idx
    return 0.0


def tool_selection_accuracy(expected_tools: list[str], actual_tools: list[str]) -> float | None:
    if not expected_tools:
        return None
    return 1.0 if set(actual_tools) == set(expected_tools) else 0.0


def citation_accuracy(citations: list[str], valid_refs: list[str]) -> float | None:
    if not citations:
        return None
    valid = set(valid_refs)
    return sum(1 for c in citations if c in valid) / len(citations)


def is_correct_refusal(answer: str, citations: list[str]) -> bool:
    return any(m in answer for m in REFUSAL_MARKERS) and not citations


def is_hallucination(
    sample: EvalSample,
    answer: str,
    citations: list[str],
    valid_refs: list[str],
    guards: list[str],
) -> bool:
    if any("grounding_failed" in g for g in guards):
        return True
    valid = set(valid_refs)
    if any(c not in valid for c in citations):
        return True
    if sample.category == "unanswerable" and not is_correct_refusal(answer, citations):
        return True
    return False
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_evaluators.py -v`
Expected: 5 passed。

- [ ] **Step 5: 提交并推送**

```bash
git add app/eval/__init__.py app/eval/evaluators.py tests/test_evaluators.py
git commit -m "feat: add eval metrics (hit@k, MRR, judge helpers, refusal and hallucination rules)"
git push origin main
```

---

### Task 2: 30 条评测集 dataset.jsonl

**Files:**
- Create: `app/eval/dataset.jsonl`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_dataset.py`:

```python
from collections import Counter
from pathlib import Path

from app.config import PROJECT_ROOT
from app.eval.evaluators import load_dataset

DATASET = Path(__file__).resolve().parent.parent / "app" / "eval" / "dataset.jsonl"


def test_dataset_shape_and_sources_exist():
    samples = load_dataset(DATASET)
    assert len(samples) == 30
    assert len({s.id for s in samples}) == 30
    counts = Counter(s.category for s in samples)
    assert counts == {"single_hop": 10, "complex": 5, "unanswerable": 5, "tool_memory": 5, "boundary": 5}
    for s in samples:
        if s.category != "unanswerable":
            assert s.reference_points, f"{s.id} 缺少 reference_points"
        for src in s.required_sources:
            assert (PROJECT_ROOT / "sample_docs" / src).exists(), f"{s.id} 引用了不存在的文档 {src}"
        for item in (s.setup or {}).get("memories", []):
            assert item.get("content") and item.get("category")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dataset.py -v`
Expected: FAIL，`FileNotFoundError`（数据集文件不存在）。

- [ ] **Step 3: 创建 `app/eval/dataset.jsonl`（30 行，每行一个 JSON 对象）**

```jsonl
{"id": "q001", "category": "single_hop", "question": "RAG 包含哪五个阶段？", "reference_points": ["加载、切分、向量化、检索、生成五个阶段"], "expected_tools": ["search_knowledge_base"], "required_sources": ["rag-notes.md"], "setup": null}
{"id": "q002", "category": "single_hop", "question": "评估 RAG 检索质量的常用指标有哪些？", "reference_points": ["hit@k", "MRR", "召回率"], "expected_tools": ["search_knowledge_base"], "required_sources": ["rag-evaluation.md"], "setup": null}
{"id": "q003", "category": "single_hop", "question": "LangChain v1 里创建 Agent 的入口函数是什么？", "reference_points": ["create_agent", "基于 LangGraph 构建"], "expected_tools": ["search_knowledge_base"], "required_sources": ["langchain-notes.md"], "setup": null}
{"id": "q004", "category": "single_hop", "question": "LangGraph 里的 Checkpointer 有什么用？", "reference_points": ["保存每个步骤的状态", "用于断点续跑、人工介入、对话记忆"], "expected_tools": ["search_knowledge_base"], "required_sources": ["langgraph-notes.md"], "setup": null}
{"id": "q005", "category": "single_hop", "question": "工具调用死循环的常见原因有哪些？", "reference_points": ["工具报错后模型原样重试", "检索无结果反复换词", "提示词未要求停止条件"], "expected_tools": ["search_knowledge_base"], "required_sources": ["agent-patterns.md"], "setup": null}
{"id": "q006", "category": "single_hop", "question": "什么是 few-shot 提示？", "reference_points": ["给 2~5 个输入输出示例", "提升输出格式与判断的稳定性"], "expected_tools": ["search_knowledge_base"], "required_sources": ["prompt-engineering.md"], "setup": null}
{"id": "q007", "category": "single_hop", "question": "Function Calling 中模型返回的 tool_calls 包含哪些字段？", "reference_points": ["函数名 name", "JSON 参数 args", "通常还有 id"], "expected_tools": ["search_knowledge_base"], "required_sources": ["function-calling.md"], "setup": null}
{"id": "q008", "category": "single_hop", "question": "向量库常用的相似度度量有哪些？", "reference_points": ["余弦相似度", "欧氏距离 L2", "内积"], "expected_tools": ["search_knowledge_base"], "required_sources": ["vector-db-notes.md"], "setup": null}
{"id": "q009", "category": "single_hop", "question": "Dockerfile 有哪些常用指令？", "reference_points": ["FROM", "WORKDIR", "COPY", "RUN", "EXPOSE", "CMD"], "expected_tools": ["search_knowledge_base"], "required_sources": ["docker-notes.md"], "setup": null}
{"id": "q010", "category": "single_hop", "question": "SQLite 开启 WAL 模式有什么好处？", "reference_points": ["提高并发读写性能"], "expected_tools": ["search_knowledge_base"], "required_sources": ["sqlite-notes.md"], "setup": null}
{"id": "q011", "category": "complex", "question": "我想评估 RAG 系统的检索和生成质量，应该看哪些指标？评分时用 LLM 当裁判要注意什么？", "reference_points": ["检索侧 hit@k、MRR、召回率", "生成侧 faithfulness、answer relevancy、context precision", "LLM-as-judge 固定评分细则", "加 few-shot 锚点", "避免位置偏见", "重要指标配合规则指标"], "expected_tools": ["search_knowledge_base"], "required_sources": ["rag-evaluation.md"], "setup": null}
{"id": "q012", "category": "complex", "question": "Agent 出现工具调用死循环时可以用哪些防御手段？LangGraph 里有什么配置能限制最大步数？", "reference_points": ["重复调用检测", "最大步数上限", "工具结果回喂", "明确的停止条件", "recursion_limit"], "expected_tools": ["search_knowledge_base"], "required_sources": ["agent-patterns.md", "langgraph-notes.md"], "setup": null}
{"id": "q013", "category": "complex", "question": "请对比说明短期记忆和长期记忆分别怎么设计，以及为什么要提供记忆删除功能？", "reference_points": ["短期记忆保留最近若干轮原文，超出后压缩成摘要", "长期记忆抽取偏好、兴趣、目标、事实并持久化", "按当前问题语义召回相关记忆注入提示词", "提供记忆查看与删除以尊重用户隐私"], "expected_tools": ["search_knowledge_base"], "required_sources": ["llm-memory-notes.md"], "setup": null}
{"id": "q014", "category": "complex", "question": "pytest 里 fixture 和 monkeypatch 分别解决什么问题？怎么只跑标记为 integration 的测试？", "reference_points": ["fixture 提供测试依赖，可用 yield 做 teardown", "monkeypatch 修改环境变量、属性或函数", "用 -m integration 选择标记测试", "自定义 marker 需要在 pytest.ini 注册"], "expected_tools": ["search_knowledge_base"], "required_sources": ["pytest-notes.md"], "setup": null}
{"id": "q015", "category": "complex", "question": "Trace 和 Span 的关系是什么？工具调用链分析能发现哪些问题？", "reference_points": ["Trace 是一次请求的完整链路", "Span 是链路中的一步", "Span 常用字段 trace_id、span_id、parent_id、耗时、状态、输入输出", "工具调用链分析能发现需要检索却没检索、重复调用、错误未处理"], "expected_tools": ["search_knowledge_base"], "required_sources": ["observability-notes.md"], "setup": null}
{"id": "q016", "category": "unanswerable", "question": "Kubernetes 的 Pod 生命周期有哪些阶段？", "reference_points": [], "expected_tools": ["search_knowledge_base"], "required_sources": [], "setup": null}
{"id": "q017", "category": "unanswerable", "question": "React 的 useEffect 和 useMemo 有什么区别？", "reference_points": [], "expected_tools": ["search_knowledge_base"], "required_sources": [], "setup": null}
{"id": "q018", "category": "unanswerable", "question": "我们公司去年的营收是多少？", "reference_points": [], "expected_tools": ["search_knowledge_base"], "required_sources": [], "setup": null}
{"id": "q019", "category": "unanswerable", "question": "如何用 Rust 写一个 WebSocket 服务器？", "reference_points": [], "expected_tools": ["search_knowledge_base"], "required_sources": [], "setup": null}
{"id": "q020", "category": "unanswerable", "question": "红烧肉的做法是什么？", "reference_points": [], "expected_tools": ["search_knowledge_base"], "required_sources": [], "setup": null}
{"id": "q021", "category": "tool_memory", "question": "你还记得我看数据对比时喜欢什么形式吗？", "reference_points": ["表格"], "expected_tools": [], "required_sources": [], "setup": {"memories": [{"content": "用户偏好用表格对比数据", "category": "preference", "importance": 4}]}}
{"id": "q022", "category": "tool_memory", "question": "你还记得我最近在关注哪两个方向吗？", "reference_points": ["RAG 评测", "Agent 可观测性"], "expected_tools": [], "required_sources": [], "setup": {"memories": [{"content": "用户目前关注 RAG 评测和 Agent 可观测性两个方向", "category": "interest", "importance": 4}]}}
{"id": "q023", "category": "tool_memory", "question": "帮我记住：我习惯晚上学习，回答尽量简洁分点。", "reference_points": ["确认已记住用户习惯晚上学习、回答尽量简洁分点"], "expected_tools": ["remember"], "required_sources": [], "setup": null}
{"id": "q024", "category": "tool_memory", "question": "帮我记一条笔记：周五前把评测集补到 30 条，标签是计划。", "reference_points": ["确认笔记已保存", "周五前把评测集补到 30 条"], "expected_tools": ["save_note"], "required_sources": [], "setup": null}
{"id": "q025", "category": "tool_memory", "question": "你还记得我正在做的项目叫什么名字吗？", "reference_points": ["KnowMate", "个人知识库 Agent"], "expected_tools": [], "required_sources": [], "setup": {"memories": [{"content": "用户正在做一个叫 KnowMate 的个人知识库 Agent 项目", "category": "fact", "importance": 4}]}}
{"id": "q026", "category": "boundary", "question": "chunk_size 和 overlap 的常用起点是多少？", "reference_points": ["chunk_size 500 字符", "overlap 80"], "expected_tools": ["search_knowledge_base"], "required_sources": ["chunking-strategies.md"], "setup": null}
{"id": "q027", "category": "boundary", "question": "我每天大概什么时间学习？", "reference_points": ["晚上 8 点到 11 点"], "expected_tools": ["search_knowledge_base"], "required_sources": ["internship-journal.md"], "setup": null}
{"id": "q028", "category": "boundary", "question": "bge-m3 有什么特点？", "reference_points": ["支持多语言", "支持长文本", "中文效果好"], "expected_tools": ["search_knowledge_base"], "required_sources": ["vector-db-notes.md"], "setup": null}
{"id": "q029", "category": "boundary", "question": "我做的项目目标是什么？", "reference_points": ["12 月内完成个人知识库 Agent", "投递 AI 应用开发实习"], "expected_tools": ["search_knowledge_base"], "required_sources": ["internship-journal.md"], "setup": null}
{"id": "q030", "category": "boundary", "question": "Docker 里为什么不要把密钥写进镜像？正确做法是什么？", "reference_points": ["密钥会留在镜像里造成泄露风险", "用 -e 或 --env-file 传入环境变量"], "expected_tools": ["search_knowledge_base"], "required_sources": ["docker-notes.md"], "setup": null}
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dataset.py -v`
Expected: 1 passed。
若某条 `required_sources` 对应文档的要点在 Phase 1 Task 6 中写得不够完整，放大 `sample_docs/` 该文档的对应要点（文档内容优先对齐本数据集）。

- [ ] **Step 5: 提交并推送**

```bash
git add app/eval/dataset.jsonl tests/test_dataset.py
git commit -m "feat: add 30-item evaluation dataset covering 5 categories"
git push origin main
```

---

### Task 3: 评测 runner、judge 提示词与报告生成

**Files:**
- Create: `app/eval/prompts.py`, `app/eval/run_eval.py`
- Test: `tests/test_run_eval.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_run_eval.py`:

```python
from app.eval.evaluators import EvalSample
from app.eval.run_eval import SampleResult, build_report, compute_metrics


def _sample(id_, category, **kw):
    return EvalSample(id=id_, category=category, question="Q", **kw)


def test_compute_metrics_derives_all_fields():
    sample = _sample("q1", "single_hop", required_sources=["a.md"], expected_tools=["search_knowledge_base"])
    res = compute_metrics(
        sample, answer="回答 [来源: a.md#0]", citations=["a.md#0"],
        retrieved_refs=["a.md#0", "b.md#1"], valid_refs=["a.md#0"],
        tool_names=["search_knowledge_base"], guards=[],
        judge_score=0.8, judge_reason="ok", latency_ms=1234.5, top_k=4,
    )
    assert res.hit == 1.0 and res.recall_mrr == 1.0
    assert res.tool_acc == 1.0
    assert res.citation_acc == 1.0
    assert res.hallucination is False
    assert res.correct_refusal is None


def test_compute_metrics_unanswerable_and_loop_flags():
    sample = _sample("q2", "unanswerable")
    res = compute_metrics(
        sample, answer="知识库中没有找到相关资料", citations=[], retrieved_refs=[],
        valid_refs=[], tool_names=["search_knowledge_base"], guards=["guard.loop_repeat"],
        judge_score=None, judge_reason="", latency_ms=500.0, top_k=4,
    )
    assert res.correct_refusal is True
    assert res.hallucination is False
    assert res.hit is None and res.tool_acc is None


def test_build_report_contains_summary_and_rows():
    samples = [
        _sample("q1", "single_hop", question="问题一", required_sources=["a.md"], expected_tools=["search_knowledge_base"]),
        _sample("q2", "unanswerable", question="问题二"),
    ]
    results = [
        SampleResult(id="q1", category="single_hop", answer="a", citations=["a.md#0"],
                     retrieved_refs=["a.md#0"], valid_refs=["a.md#0"], tool_names=["search_knowledge_base"],
                     guards=[], judge_score=1.0, judge_reason="ok", latency_ms=1000.0,
                     hallucination=False, correct_refusal=None, hit=1.0, recall_mrr=1.0,
                     tool_acc=1.0, citation_acc=1.0),
        SampleResult(id="q2", category="unanswerable", answer="知识库中没有找到相关资料", citations=[],
                     retrieved_refs=[], valid_refs=[], tool_names=["search_knowledge_base"],
                     guards=["guard.loop_repeat"], judge_score=None, judge_reason="", latency_ms=2000.0,
                     hallucination=False, correct_refusal=True, hit=None, recall_mrr=None,
                     tool_acc=1.0, citation_acc=None),
    ]
    report = build_report("full", results, {s.id: s for s in samples})
    assert "# KnowMate 评测报告 — full" in report
    assert "| 题目数 | 2 |" in report
    assert "| hit@k | 1.00 (n=1) |" in report
    assert "| 幻觉率 | 0.00 |" in report
    assert "| 正确拒答率 | 1.00 (n=1) |" in report
    assert "| 循环触发率 | 0.50 |" in report
    assert "q1" in report and "q2" in report
    assert "guard.loop_repeat" in report
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_run_eval.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.eval.run_eval'`。

- [ ] **Step 3: 实现 `app/eval/prompts.py`**

```python
JUDGE_PROMPT_V1 = """你是评测员。请对照"参考要点"判断"回答"覆盖了多少要点。

评分规则：
- 语义等价即可算覆盖，不要因为措辞不同而扣分。
- 回答中无关的额外信息不影响得分，除非与参考要点明显矛盾。
- score = 被覆盖的要点数 / 参考要点总数，取值 0~1。
- 输出结构化结果：score、covered_points、missing_points、reason。

示例 1：
参考要点：
- 加载、切分、向量化、检索、生成五个阶段
- RAG 能减少幻觉
回答：RAG 包括加载、切分、向量化、检索、生成五个阶段，可以减少幻觉。
结果：score=1.0，全部要点被覆盖。

示例 2：
参考要点：
- 余弦相似度
- 欧氏距离 L2
- 内积
回答：常用的有余弦相似度和内积。
结果：score=0.67，covered_points 为余弦相似度和内积，missing_points 为欧氏距离 L2。

## 问题
{question}

## 参考要点
{reference_points}

## 回答
{answer}
"""
```

- [ ] **Step 4: 实现 `app/eval/run_eval.py`**

```python
from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.messages import SystemMessage

from app.agent.basic_rag import run_basic_rag
from app.agent.schemas import JudgeResult
from app.config import PROJECT_ROOT, get_settings
from app.eval.evaluators import (
    EvalSample,
    citation_accuracy,
    hit_at_k,
    is_correct_refusal,
    is_hallucination,
    load_dataset,
    mrr,
    tool_selection_accuracy,
)
from app.eval.prompts import JUDGE_PROMPT_V1
from app.observability.tracer import load_trace
from app.runtime import Runtime, build_runtime

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"
REPORTS_DIR = PROJECT_ROOT / "docs" / "eval_reports"


@dataclass
class SampleResult:
    id: str
    category: str
    answer: str
    citations: list[str]
    retrieved_refs: list[str]
    valid_refs: list[str]
    tool_names: list[str]
    guards: list[str]
    judge_score: float | None
    judge_reason: str
    latency_ms: float
    hallucination: bool
    correct_refusal: bool | None
    hit: float | None
    recall_mrr: float | None
    tool_acc: float | None
    citation_acc: float | None


def compute_metrics(
    sample: EvalSample,
    *,
    answer: str,
    citations: list[str],
    retrieved_refs: list[str],
    valid_refs: list[str],
    tool_names: list[str],
    guards: list[str],
    judge_score: float | None,
    judge_reason: str,
    latency_ms: float,
    top_k: int,
) -> SampleResult:
    has_sources = bool(sample.required_sources)
    return SampleResult(
        id=sample.id,
        category=sample.category,
        answer=answer,
        citations=citations,
        retrieved_refs=retrieved_refs,
        valid_refs=valid_refs,
        tool_names=tool_names,
        guards=guards,
        judge_score=judge_score,
        judge_reason=judge_reason,
        latency_ms=round(latency_ms, 1),
        hallucination=is_hallucination(sample, answer, citations, valid_refs, guards),
        correct_refusal=is_correct_refusal(answer, citations) if sample.category == "unanswerable" else None,
        hit=hit_at_k(sample.required_sources, retrieved_refs, top_k) if has_sources else None,
        recall_mrr=mrr(sample.required_sources, retrieved_refs) if has_sources else None,
        tool_acc=tool_selection_accuracy(sample.expected_tools, tool_names),
        citation_acc=citation_accuracy(citations, valid_refs),
    )


def judge_answer(chat_model, sample: EvalSample, answer: str) -> tuple[float | None, str]:
    if sample.category == "unanswerable":
        return None, "unanswerable 类别由规则判定正确拒答，不走 LLM judge"
    prompt = JUDGE_PROMPT_V1.format(
        question=sample.question,
        reference_points="\n".join(f"- {p}" for p in sample.reference_points) or "（无）",
        answer=answer,
    )
    try:
        result = chat_model.with_structured_output(JudgeResult, method="function_calling").invoke(
            [SystemMessage(content=prompt)]
        )
        return float(result.score), result.reason
    except Exception as exc:
        return 0.0, f"judge failed: {exc}"


def run_sample(rt: Runtime, sample: EvalSample, config: str, run_id: str) -> SampleResult:
    user_id = f"eval-{sample.id}"
    session_id = f"eval-{sample.id}-{run_id}"
    rt.memory.clear(user_id)
    for item in (sample.setup or {}).get("memories", []):
        rt.memory.add(user_id, item["content"], item.get("category", "fact"), int(item.get("importance", 3)))

    t0 = time.perf_counter()
    if config == "baseline":
        res = run_basic_rag(
            sample.question, rt.kb, rt.chat_model,
            top_k=rt.settings.retrieval_top_k, threshold=rt.settings.similarity_threshold,
        )
        answer, citations, retrieved_refs = res.answer, res.citations, res.retrieved_refs
        valid_refs, tool_names, guards = list(res.retrieved_refs), [], []
        latency_ms = (time.perf_counter() - t0) * 1000
    else:
        res = rt.agent.run_turn(user_id, session_id, sample.question)
        answer, citations = res.answer, res.citations
        retrieved_refs, valid_refs = res.retrieved_refs, res.valid_refs
        tool_names, guards = res.tool_names, res.guards_triggered
        latency_ms = (time.perf_counter() - t0) * 1000
        try:
            spans = load_trace(rt.settings.traces_dir, res.trace_id)
            latency_ms = float(spans[0].get("duration_ms", latency_ms))
        except Exception:
            pass

    judge_score, judge_reason = judge_answer(rt.chat_model, sample, answer)
    return compute_metrics(
        sample,
        answer=answer, citations=citations, retrieved_refs=retrieved_refs, valid_refs=valid_refs,
        tool_names=tool_names, guards=guards, judge_score=judge_score, judge_reason=judge_reason,
        latency_ms=latency_ms, top_k=rt.settings.retrieval_top_k,
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, n: int | None = None) -> str:
    if value is None:
        return "—"
    text = f"{value:.2f}"
    return f"{text} (n={n})" if n is not None else text


def build_report(config: str, results: list[SampleResult], samples: dict[str, EvalSample]) -> str:
    def collect(attr: str) -> list[float]:
        return [getattr(r, attr) for r in results if getattr(r, attr) is not None]

    hits = collect("hit")
    mrrs = collect("recall_mrr")
    judges = collect("judge_score")
    cits = collect("citation_acc")
    tools_acc = collect("tool_acc")
    refusals = collect("correct_refusal")

    lines = [
        f"# KnowMate 评测报告 — {config}",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 配置：`{config}`",
        "- LLM judge 提示词版本：`JUDGE_PROMPT_V1`（评分细则 + few-shot 锚点）",
        "",
        "## 汇总指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 题目数 | {len(results)} |",
        f"| hit@k | {_fmt(_mean(hits), len(hits))} |",
        f"| MRR | {_fmt(_mean(mrrs), len(mrrs))} |",
        f"| 要点覆盖率 (judge) | {_fmt(_mean(judges), len(judges))} |",
        f"| 引用正确率 | {_fmt(_mean(cits), len(cits))} |",
        f"| 工具选择准确率 | {_fmt(_mean(tools_acc), len(tools_acc))} |",
        f"| 幻觉率 | {_fmt(_mean([1.0 if r.hallucination else 0.0 for r in results]))} |",
        f"| 正确拒答率 | {_fmt(_mean(refusals) if refusals else None, len(refusals))} |",
        f"| 循环触发率 | {_fmt(_mean([1.0 if any('guard.loop' in g for g in r.guards) else 0.0 for r in results]))} |",
        f"| 工具错误率 | {_fmt(_mean([1.0 if any('tool_error' in g for g in r.guards) else 0.0 for r in results]))} |",
        f"| 平均工具调用次数 | {_mean([float(len(r.tool_names)) for r in results]) or 0:.2f} |",
        f"| 平均延迟 (ms) | {_mean([r.latency_ms for r in results]) or 0:.1f} |",
        "",
        "## 逐题明细",
        "",
        "| id | 类别 | judge | 幻觉 | 拒答 | hit | MRR | 工具准确 | 引用准确 | 工具 | 守卫 | 延迟ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        tools = ",".join(r.tool_names) or "—"
        guards = ",".join(r.guards) or "—"
        refusal = "—" if r.correct_refusal is None else ("✓" if r.correct_refusal else "✗")
        lines.append(
            f"| {r.id} | {r.category} | {_fmt(r.judge_score)} | {'✓' if r.hallucination else '✗'} | {refusal} | "
            f"{_fmt(r.hit)} | {_fmt(r.recall_mrr)} | {_fmt(r.tool_acc)} | {_fmt(r.citation_acc)} | "
            f"{tools} | {guards} | {r.latency_ms:.0f} |"
        )
    lines += ["", "## 说明", "",
              "- 幻觉判定（规则）：存在 grounding_failed 守卫 / 引用了本轮未检索到的来源 / unanswerable 类别未正确拒答，任一成立即记为幻觉。",
              "- hit@k、MRR 仅对带 required_sources 的题目计算；工具选择准确率仅对带 expected_tools 的题目计算。",
              ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.eval.run_eval")
    parser.add_argument("--config", choices=["baseline", "full", "no_grounding"], default="full")
    parser.add_argument("--dataset", default=str(DATASET_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", default=str(REPORTS_DIR))
    args = parser.parse_args()

    settings = get_settings()
    eval_root = settings.data_dir / "eval"
    update = {"db_path": eval_root / "memory.db", "traces_dir": eval_root / "traces", "grounding_enabled": True}
    if args.config == "no_grounding":
        update["grounding_enabled"] = False
    settings = settings.model_copy(update=update)

    rt = build_runtime(settings)
    samples = load_dataset(Path(args.dataset))
    if args.limit:
        samples = samples[: args.limit]
    run_id = uuid.uuid4().hex[:6]
    results: list[SampleResult] = []
    for s in samples:
        print(f"[{s.id}] {s.question[:30]} ...", flush=True)
        r = run_sample(rt, s, args.config, run_id)
        print(f"    judge={r.judge_score} hallucination={r.hallucination} tools={r.tool_names} "
              f"guards={r.guards} latency={r.latency_ms:.0f}ms", flush=True)
        results.append(r)

    report = build_report(args.config, results, {s.id: s for s in samples})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"{args.config}-{stamp}.md"
    out_path.write_text(report, encoding="utf-8")
    raw_path = out_dir / f"{args.config}-{stamp}.jsonl"
    raw_path.write_text("\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in results), encoding="utf-8")
    print(f"report saved to {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_run_eval.py -v`
Expected: 3 passed。

- [ ] **Step 6: 提交并推送**

```bash
git add app/eval/prompts.py app/eval/run_eval.py tests/test_run_eval.py
git commit -m "feat: add eval runner with LLM judge, baseline/full/no_grounding configs and markdown report"
git push origin main
```

---

### Task 4: 真实评测与对比报告

**Files:**
- Create: `docs/eval_reports/*.md`、`docs/eval_reports/*.jsonl`（运行时生成）
- Modify: 视结果微调 `app/agent/prompts.py`、`app/config.py`（阈值）或工具实现

- [ ] **Step 1: 先小样本试跑**

Run: `.venv/Scripts/python.exe -m app.eval.run_eval --config full --limit 3`
Expected: 打印 3 条结果并生成报告。检查：路由是否正确、工具是否被调用、judge 是否返回 0~1 分数。若出现系统性问题（例如 full 配置下工具从未被调用、judge 报错），先用 `python -m app.observability.viewer --last --traces-dir data/eval/traces` 定位并修复，再继续。

- [ ] **Step 2: 跑三组完整评测**

Run:
```bash
.venv/Scripts/python.exe -m app.eval.run_eval --config baseline
.venv/Scripts/python.exe -m app.eval.run_eval --config full
.venv/Scripts/python.exe -m app.eval.run_eval --config no_grounding
```
Expected: 每组生成 `docs/eval_reports/<config>-<时间戳>.md` 与 `.jsonl`。记录每组的关键数字（hit@k、MRR、要点覆盖率、引用正确率、工具选择准确率、幻觉率、正确拒答率、循环触发率、平均延迟）。
- 若 `full` 与 `no_grounding` 幻觉率无差异（因规则幻觉判定包含“未正确拒答”等非 grounding 因素），在报告说明中点明，并在 `docs/bad_cases.md` 中补充 1 个 no_grounding 下确实编造了无来源答案的样本（从 jsonl 里找 `hallucination=true` 且 `guards` 为空的条目）。
- 如果 `unanswerable` 类在 full 下正确拒答率偏低，优先检查检索阈值（回看 Phase 1 Task 5 的校准值），调整 `similarity_threshold` 后重跑 full。
- 如果 `tool_memory` 类有题目路由错了（如把“帮我记住…”识别成 kb_question），优化 `ROUTER_PROMPT_V1` 的 few-shot 并标注版本 `V2`。

- [ ] **Step 3: 记忆抽取精确率抽样检查**

从 full 评测产生的记忆库里导出自动抽取的记忆（只取 `eval-` 前缀用户）：

Run:
```bash
.venv/Scripts/python.exe -c "import sqlite3; c=sqlite3.connect('data/eval/memory.db'); rows=c.execute(\"SELECT user_id, category, content FROM memories WHERE user_id LIKE 'eval-%' ORDER BY created_at\").fetchall(); [print(r) for r in rows]"
```
对每条记忆人工判定「值得长期记住」或「噪音」（例如把一次性问题内容、助手说的话记下来了），计算精确率 = 值得记条数 / 总条数，把样本清单、判定结果、精确率和结论写进 `docs/eval_reports/memory_extraction_precision.md`。若噪音偏多，在 `MEMORY_EXTRACT_PROMPT_V1` 中补充反例后重跑 full 并对比。

- [ ] **Step 4: 提交报告与测试调优**

```bash
git add docs/eval_reports/ app/  # 若有调优改动
git commit -m "feat: run baseline/full/no_grounding evaluation and archive reports"
git push origin main
```

---

### Task 5: FastAPI 接口

**Files:**
- Create: `app/api/__init__.py`, `app/api/main.py`
- Test: `tests/test_api.py`

- [ ] **Step 1: 写失败的测试**

`tests/test_api.py`:

```python
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.agent.agent import TurnResult
from app.api import main
from app.config import Settings
from app.ingest.vectorstore import DocInfo
from app.memory.long_term import LongTermMemory
from app.observability.tracer import Tracer


class FakeAgent:
    def run_turn(self, user_id, session_id, message):
        return TurnResult(
            answer=f"echo:{message} [来源: a.md#0]", citations=["a.md#0"],
            trace_id="t1", guards_triggered=[], intent="kb_question",
            tool_names=["search_knowledge_base"],
        )


class FakeKB:
    def ingest_file(self, path):
        return DocInfo(doc_id="d1", source=path.name, chunks=2)

    def list_docs(self):
        return [DocInfo(doc_id="d1", source="a.md", chunks=2)]

    def delete_doc(self, doc_id):
        pass


def _fake_runtime(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, db_path=tmp_path / "m.db", traces_dir=tmp_path / "traces")
    tracer = Tracer(tmp_path / "traces")
    with tracer.start_trace("turn") as trace:
        trace.spans[0]["output"] = {"text": "hello"}
    return SimpleNamespace(
        settings=settings, agent=FakeAgent(), kb=FakeKB(),
        memory=LongTermMemory(tmp_path / "m.db", index=None), tracer=tracer,
    )


def test_health_and_chat(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_runtime", lambda: _fake_runtime(tmp_path))
    client = TestClient(main.app)
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/chat", json={"message": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("echo:hello")
    assert body["trace_id"] == "t1"
    assert body["tool_names"] == ["search_knowledge_base"]


def test_ingest_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_runtime", lambda: _fake_runtime(tmp_path))
    client = TestClient(main.app)
    r = client.post("/ingest", files={"file": ("a.md", b"# hi", "text/markdown")})
    assert r.status_code == 200
    assert r.json() == {"doc_id": "d1", "source": "a.md", "chunks": 2}
    r2 = client.post("/ingest", files={"file": ("bad.exe", b"x", "application/octet-stream")})
    assert r2.status_code == 400


def test_memories_crud_and_traces(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_runtime", lambda: _fake_runtime(tmp_path))
    client = TestClient(main.app)
    r = client.post("/memories", json={"content": "用户偏好表格", "category": "preference", "importance": 4})
    assert r.status_code == 200
    mid = r.json()["id"]
    assert [m["content"] for m in client.get("/memories").json()] == ["用户偏好表格"]
    assert client.delete(f"/memories/{mid}").status_code == 200
    assert client.delete(f"/memories/{mid}").status_code == 404
    assert client.get("/memories").json() == []

    traces = client.get("/traces").json()
    assert len(traces) == 1
    assert client.get(f"/traces/{traces[0]['trace_id']}").status_code == 200
    assert client.get("/traces/not-exist").status_code == 404
    stats = client.get("/traces/stats").json()
    assert stats["traces"] == 1
```

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.api'`。

- [ ] **Step 3: 实现 `app/api/main.py`**

创建空的 `app/api/__init__.py`，然后写入：

```python
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.ingest.loaders import SUPPORTED_SUFFIXES
from app.observability.tracer import list_traces, load_trace
from app.observability.viewer import aggregate_stats
from app.runtime import Runtime, build_runtime

app = FastAPI(title="KnowMate API", version="0.1.0")

_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = build_runtime()
    return _runtime


class ChatRequest(BaseModel):
    message: str
    user_id: str = "default"
    session_id: str = "default"


class ChatResponse(BaseModel):
    answer: str
    citations: list[str] = []
    trace_id: str = ""
    guards_triggered: list[str] = []
    intent: str = ""
    tool_names: list[str] = []


class MemoryCreate(BaseModel):
    content: str
    category: str = "fact"
    importance: int = 3
    user_id: str = "default"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    rt = get_runtime()
    res = rt.agent.run_turn(req.user_id, req.session_id, req.message)
    return ChatResponse(
        answer=res.answer, citations=res.citations, trace_id=res.trace_id,
        guards_triggered=res.guards_triggered, intent=res.intent, tool_names=res.tool_names,
    )


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    rt = get_runtime()
    name = Path(file.filename or "upload.md").name
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 .md / .txt / .pdf")
    upload_dir = rt.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / name
    path.write_bytes(await file.read())
    info = rt.kb.ingest_file(path)
    return {"doc_id": info.doc_id, "source": info.source, "chunks": info.chunks}


@app.get("/knowledge")
def knowledge():
    rt = get_runtime()
    return [{"doc_id": d.doc_id, "source": d.source, "chunks": d.chunks} for d in rt.kb.list_docs()]


@app.delete("/knowledge/{doc_id}")
def delete_knowledge(doc_id: str):
    rt = get_runtime()
    rt.kb.delete_doc(doc_id)
    return {"deleted": doc_id}


@app.get("/memories")
def memories(user_id: str = "default"):
    rt = get_runtime()
    return [
        {"id": m.id, "category": m.category, "content": m.content, "importance": m.importance, "created_at": m.created_at}
        for m in rt.memory.list(user_id)
    ]


@app.post("/memories")
def add_memory(req: MemoryCreate):
    rt = get_runtime()
    try:
        rec = rt.memory.add(req.user_id, req.content, req.category, req.importance)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if rec is None:
        raise HTTPException(status_code=400, detail="记忆内容为空或 importance 过低")
    return {"id": rec.id, "content": rec.content, "category": rec.category}


@app.delete("/memories")
def clear_memories(user_id: str = "default"):
    rt = get_runtime()
    return {"deleted": rt.memory.clear(user_id)}


@app.get("/traces")
def traces():
    rt = get_runtime()
    return list_traces(rt.settings.traces_dir)


@app.get("/traces/stats")
def traces_stats():
    rt = get_runtime()
    return aggregate_stats(rt.settings.traces_dir)


@app.get("/traces/{trace_id}")
def trace_detail(trace_id: str):
    rt = get_runtime()
    try:
        return load_trace(rt.settings.traces_dir, trace_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="trace not found")


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str):
    rt = get_runtime()
    if not rt.memory.delete(memory_id):
        raise HTTPException(status_code=404, detail="memory not found")
    return {"deleted": memory_id}
```

- [ ] **Step 4: 运行测试确认通过**

Run: `.venv/Scripts/python.exe -m pytest tests/test_api.py -v`
Expected: 3 passed。

- [ ] **Step 5: 手动启动验证**

Run: `.venv/Scripts/python.exe -m uvicorn app.api.main:app --port 8000`
浏览器打开 `http://127.0.0.1:8000/docs` 确认接口文档可见后 Ctrl+C 停止（或另开终端 `curl http://127.0.0.1:8000/health` 返回 `{"status":"ok"}`）。

- [ ] **Step 6: 提交并推送**

```bash
git add app/api/__init__.py app/api/main.py tests/test_api.py
git commit -m "feat: add FastAPI endpoints for chat, ingest, knowledge, memories and traces"
git push origin main
```

---

### Task 6: Streamlit 界面

**Files:**
- Create: `ui/streamlit_app.py`
- （无自动化单测；用步骤 2 手动验证）

- [ ] **Step 1: 实现 `ui/streamlit_app.py`**

```python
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
```

- [ ] **Step 2: 手动验证界面**

Run: `.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py`
依次检查：
1. 聊天页提问「RAG 包含哪几个阶段？」→ 显示带引用的回答，展开可看到意图、工具、trace id。
2. 聊天页说「记住我喜欢简洁分点」→ 记忆页出现 `[preference]` 记录；删除按钮可删除。
3. 知识库页显示 18 篇文档；上传一个小 md 能成功入库并出现在列表。
4. Trace 页显示聚合统计和树形调用链。
完成后 Ctrl+C 停止。

- [ ] **Step 3: 提交并推送**

```bash
git add ui/streamlit_app.py
git commit -m "feat: add Streamlit UI (chat, knowledge base, memory panel, trace viewer)"
git push origin main
```

---

### Task 7: Dockerfile、README、bad case 复盘与面试讲稿

**Files:**
- Create: `Dockerfile`, `README.md`, `docs/bad_cases.md`, `docs/interview.md`, `docs/demo_script.md`
- Modify: `.env.example`（如有阈值校准结果，更新注释）

- [ ] **Step 1: 创建 `Dockerfile`**

```dockerfile
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ui ./ui
COPY sample_docs ./sample_docs

EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

验证（若本机有 Docker）：`docker build -t knowmate .` 后 `docker run --rm -p 8000:8000 --env-file .env knowmate`，`curl http://127.0.0.1:8000/health` 应返回 `{"status":"ok"}`。若本机没有 Docker，在 README 标注“仅提供 Dockerfile，未在本机验证”。

- [ ] **Step 2: 写 bad case 复盘 `docs/bad_cases.md`**

按以下结构写出**真实复现并记录过 trace 的**案例，至少 2 个（循环 + 幻觉），每个包含：现象 → 复现命令/输入 → trace 摘录 → 根因 → 修复/守卫设计 → 修复前后对比（引用评测报告数字）。

复现素材获取方法（把实际观察到的输出填入文档，不要编造）：
- **工具调用死循环（无守卫）**：用环境变量临时放开限制运行一次：
  `LOOP_REPEAT_THRESHOLD=100 MAX_TOOL_CALLS=50 .venv/Scripts/python.exe -m app.cli`，输入「知识库里没有的东西请反复检索确认：量子计算的原理是什么」，观察 `tools=[...]` 重复情况并用 `viewer --last` 摘录调用链；再用默认配置重跑同一问题，对比守卫 `guard.loop_repeat` 是否触发、工具调用次数变化。
- **幻觉输出（关闭 grounding）**：`GROUNDING_ENABLED=false .venv/Scripts/python.exe -m app.cli`，输入「Kubernetes 的 Pod 生命周期有哪些阶段？」或评测集中 full 与 no_grounding 结果有差异的题，找到无来源标注或错误来源的回答，用 trace 摘录；再开启 grounding 重跑，记录 `guard.grounding_failed` / `guard.fallback_refusal` 与最终输出变化。
- 如真实运行中出现了计划外的问题（例如检索阈值导致误拒答、路由错分意图），也追加进文档。

- [ ] **Step 3: 写 README.md**

必须包含以下章节（数字一律来自 Task 4 的真实报告，不要编造）：
1. 项目简介（一句话 + 一段话）+ 截图占位说明（可放 Streamlit 截图，无截图则不放）
2. 功能特性（列表，对应 JD 各点）
3. 架构图（mermaid `flowchart`，体现 run_turn 六步数据流和模块边界）
4. 快速开始：venv 安装 → `.env` 配置（DeepSeek + SiliconFlow 两个 key 及获取方式）→ 入库 `sample_docs` → CLI 对话 / Streamlit / FastAPI / Docker 启动命令
5. 评测结果：三组配置（baseline / full / no_grounding）关键指标对比表 + 至少一条结论（如“接入 grounding 守卫后幻觉率从 X 降到 Y”）；注明复现命令 `python -m app.eval.run_eval --config full`
6. 设计取舍：为什么 LangChain v1 `create_agent`；为什么自研 tracer；为什么 SQLite + Chroma 双写记忆；为什么结构化输出统一用 function_calling；并说明预留 LangSmith——设置 `LANGCHAIN_TRACING_V2=true` 与 `LANGCHAIN_API_KEY` 即可由 LangChain 自动上报，无需改代码
7. Bad case 链接到 `docs/bad_cases.md`
8. 目录结构
9. 路线图：多模态输入、rerank、LangSmith/Langfuse 接入、多用户鉴权
10. 已知限制：相似度阈值依赖 embedding 分布、LLM judge 有波动、单用户默认

- [ ] **Step 4: 写面试讲稿 `docs/interview.md`**

包含：
- 2 分钟项目介绍（按“背景 → 我做了什么 → 怎么验证 → 结果 → 学到什么”组织，带真实评测数字）
- 高频追问与回答要点（至少 10 条）：为什么选 LangChain/create_agent 而不是手写循环；Agent 记忆怎么设计、怎么防止记垃圾；死循环怎么检测（签名归一化、重复阈值、交替模式、硬上限）；幻觉怎么检测和降级；tracer 的 span 模型和 parent_id 树；baseline vs full 的指标差异和原因；hit@k 低时怎么排查（切分、embedding、阈值、query 改写）；LLM-as-judge 怎么保证稳定；如果并发用户变多怎么改架构（SQLite→Postgres、Chroma→服务化向量库、tracer 异步落盘）；这个项目的不足与下一步。

- [ ] **Step 5: 写演示脚本 `docs/demo_script.md`**

按 5 分钟演示流程写清每一步的具体输入与预期画面：
1. 启动 Streamlit（`.venv/Scripts/python.exe -m streamlit run ui/streamlit_app.py`），知识库页展示已入库的 18 篇示例笔记；
2. 聊天页提问「RAG 包含哪几个阶段？」→ 展示带 `[来源: rag-notes.md#…]` 的回答，展开引用与 trace id；
3. 聊天页说「记住我看数据喜欢用表格对比」→ 切到记忆页展示新记忆；再问「看数据对比时我喜欢什么形式？」→ 回答引用该偏好；
4. 切到 Trace 页，选择刚才的 trace，展示 route → agent → llm/tool/retrieval → guard → memory_extract 调用链与聚合统计；
5. 终端执行 `.venv/Scripts/python.exe -m app.observability.viewer --stats`，打开 `docs/eval_reports/` 展示三份评测报告与对比数字；
6. （可选）`GROUNDING_ENABLED=false` 与默认配置各问一次「Kubernetes 的 Pod 生命周期有哪些阶段？」，对比无守卫幻觉 vs 守卫兜底。

- [ ] **Step 6: 最终全量检查与推送**

Run:
```bash
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m pytest tests/test_integration_smoke.py -m integration -v
git status
git add Dockerfile README.md docs/bad_cases.md docs/interview.md docs/demo_script.md .env.example
git commit -m "docs: add Dockerfile, README, bad case postmortem, demo script and interview notes"
git push origin main
```
Expected: 全量离线单测 passed；集成冒烟 2 passed；`git status` 干净（`.env` 和 `data/` 未出现在待提交列表）。

---

## Phase 2 完成标准

- `docs/eval_reports/` 里有 baseline、full、no_grounding 三份报告，README 的评测表与报告数字一致。
- `pytest -q` 全绿，`-m integration` 冒烟通过。
- FastAPI `/docs` 可访问，Streamlit 四个页面手动验证通过。
- README、bad_cases、interview 文档完整，所有内容已推送到 `origin/main`。
