import pytest

from app.ingest.loaders import load_file


def test_load_markdown(tmp_path):
    p = tmp_path / "note.md"
    p.write_text("# 标题\n\n正文内容", encoding="utf-8")
    docs = load_file(p)
    assert len(docs) == 1
    assert docs[0].page_content.startswith("# 标题")
    assert docs[0].metadata["source"] == "note.md"


def test_load_txt(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("纯文本内容", encoding="utf-8")
    docs = load_file(p)
    assert docs[0].page_content == "纯文本内容"


def test_unsupported_suffix(tmp_path):
    p = tmp_path / "a.docx"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(p)
