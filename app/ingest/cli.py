import argparse
from pathlib import Path

from app.config import Settings, get_settings
from app.ingest.vectorstore import KNOWLEDGE_COLLECTION, KnowledgeBase, get_vectorstore
from app.llm import get_embeddings


def _build_kb(settings: Settings) -> KnowledgeBase:
    vs = get_vectorstore(KNOWLEDGE_COLLECTION, get_embeddings(settings), settings.chroma_dir)
    return KnowledgeBase(vs, settings.chunk_size, settings.chunk_overlap)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.ingest.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="把文件或目录加入知识库")
    p_ingest.add_argument("paths", nargs="+")
    sub.add_parser("list", help="列出知识库文档")
    p_search = sub.add_parser("search", help="检索知识库")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=None)
    p_delete = sub.add_parser("delete", help="按 doc_id 删除文档")
    p_delete.add_argument("doc_id")

    args = parser.parse_args()
    settings = get_settings()
    kb = _build_kb(settings)

    if args.command == "ingest":
        for raw in args.paths:
            path = Path(raw)
            files = [path] if path.is_file() else sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
            )
            for f in files:
                info = kb.ingest_file(f)
                print(f"ingested {info.source} -> {info.chunks} chunks (doc_id={info.doc_id})")
    elif args.command == "list":
        for d in kb.list_docs():
            print(f"{d.doc_id}\t{d.chunks}\t{d.source}")
    elif args.command == "search":
        hits = kb.search(args.query, k=args.k or settings.retrieval_top_k, threshold=settings.similarity_threshold)
        if not hits:
            print("无相关结果")
        for h in hits:
            print(f"[{h.ref}] score={h.score:.3f} {h.content[:60].replace(chr(10), ' ')}")
    elif args.command == "delete":
        kb.delete_doc(args.doc_id)
        print(f"deleted {args.doc_id}")


if __name__ == "__main__":
    main()
