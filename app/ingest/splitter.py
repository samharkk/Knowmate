from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def make_splitter(chunk_size: int = 500, chunk_overlap: int = 80) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=CHINESE_SEPARATORS,
        keep_separator=True,
    )


def split_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content.strip()]
