from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_calibrator.corpus import build_enterprise_corpus


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build corpus, runtime-safe queries, qrels and gold labels from a local "
            "EnterpriseRAG-Bench checkout."
        )
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit-documents", type=int)
    parser.add_argument("--limit-questions", type=int)
    args = parser.parse_args()
    manifest = build_enterprise_corpus(
        args.source,
        args.output,
        force=args.force,
        limit_documents=args.limit_documents,
        limit_questions=args.limit_questions,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
