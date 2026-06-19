"""Offline evaluation against golden Q&A set."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import settings
from generation.service import RAGService
from ingestion.indexer import ingest_corpus
from retrieval.pipeline import RetrievalPipeline


@dataclass
class EvalMetrics:
    context_recall: float
    context_precision: float
    refusal_accuracy: float
    avg_confidence: float
    avg_latency_ms: float
    total: int
    details: list[dict] = field(default_factory=list)


def _recall_at_k(retrieved_doc_ids: set[str], expected_doc_ids: list[str]) -> float:
    if not expected_doc_ids:
        return 1.0 if not retrieved_doc_ids else 0.0
    hits = sum(1 for d in expected_doc_ids if d in retrieved_doc_ids)
    return hits / len(expected_doc_ids)


def _precision_at_k(retrieved_doc_ids: set[str], expected_doc_ids: list[str]) -> float:
    if not retrieved_doc_ids:
        return 0.0
    if not expected_doc_ids:
        return 0.0
    hits = sum(1 for d in retrieved_doc_ids if d in expected_doc_ids)
    return hits / len(retrieved_doc_ids)


def run_eval(
    golden_path: Path | None = None,
    modes: list[str] | None = None,
    user_acl: list[str] | None = None,
) -> dict[str, EvalMetrics]:
    golden_path = golden_path or settings.golden_path
    items = json.loads(golden_path.read_text(encoding="utf-8"))
    modes = modes or ["vector_only", "hybrid", "hybrid_rerank"]

    index = ingest_corpus()
    pipeline = RetrievalPipeline(index)
    service = RAGService(index)

    results: dict[str, EvalMetrics] = {}

    for mode in modes:
        recalls: list[float] = []
        precisions: list[float] = []
        refusal_correct: list[float] = []
        confidences: list[float] = []
        latencies: list[float] = []
        details: list[dict] = []

        for item in items:
            question = item["question"]
            expected = item.get("expected_doc_ids", [])
            out_of_scope = item.get("out_of_scope", False)
            acl = item.get("acl_tags", user_acl)

            if mode == "hybrid_rerank":
                resp = service.ask(question, user_acl=acl, retrieval_mode=mode)
                retrieved_docs = {c["doc_id"] for c in resp.citations}
                refused = resp.refused
                latency = sum(resp.timings_ms.values())
                confidence = resp.confidence
            else:
                retrieval = pipeline.retrieve(question, user_acl=acl, mode=mode)
                retrieved_docs = {sc.chunk.doc_id for sc in retrieval.chunks}
                confidence = max((sc.rerank_score for sc in retrieval.chunks), default=0.0)
                confidence = 1.0 / (1.0 + math.exp(-confidence)) if retrieval.chunks else 0.0
                refused = confidence < settings.refusal_threshold
                latency = 0.0

            recall = _recall_at_k(retrieved_docs, expected)
            precision = _precision_at_k(retrieved_docs, expected)
            recalls.append(recall)
            precisions.append(precision)
            confidences.append(confidence)
            latencies.append(latency)

            if out_of_scope:
                refusal_correct.append(1.0 if refused or not retrieved_docs else 0.0)
            else:
                refusal_correct.append(1.0 if not refused else 0.0)

            details.append(
                {
                    "id": item["id"],
                    "question": question,
                    "category": item.get("category"),
                    "recall": recall,
                    "precision": precision,
                    "retrieved_doc_ids": list(retrieved_docs),
                    "expected_doc_ids": expected,
                    "refused": refused,
                }
            )

        n = len(items)
        results[mode] = EvalMetrics(
            context_recall=round(sum(recalls) / n, 4),
            context_precision=round(sum(precisions) / n, 4),
            refusal_accuracy=round(sum(refusal_correct) / n, 4),
            avg_confidence=round(sum(confidences) / n, 4),
            avg_latency_ms=round(sum(latencies) / n, 2),
            total=n,
            details=details,
        )

    return results


def format_report(results: dict[str, EvalMetrics]) -> str:
    lines = ["# RAG Evaluation Report", ""]
    lines.append("| Mode | Context Recall | Context Precision | Refusal Accuracy | Avg Confidence | Avg Latency (ms) |")
    lines.append("|------|----------------|-------------------|------------------|----------------|------------------|")
    for mode, m in results.items():
        lines.append(
            f"| {mode} | {m.context_recall:.2%} | {m.context_precision:.2%} | "
            f"{m.refusal_accuracy:.2%} | {m.avg_confidence:.3f} | {m.avg_latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run RAG offline evaluation")
    parser.add_argument("--output", type=Path, default=settings.project_root / "eval" / "report.md")
    parser.add_argument("--json-output", type=Path, default=settings.project_root / "eval" / "report.json")
    args = parser.parse_args()

    settings.use_mock_llm = True
    results = run_eval()

    report = format_report(results)
    args.output.write_text(report, encoding="utf-8")

    json_data = {
        mode: {
            "context_recall": m.context_recall,
            "context_precision": m.context_precision,
            "refusal_accuracy": m.refusal_accuracy,
            "avg_confidence": m.avg_confidence,
            "avg_latency_ms": m.avg_latency_ms,
            "total": m.total,
        }
        for mode, m in results.items()
    }
    args.json_output.write_text(json.dumps(json_data, indent=2), encoding="utf-8")
    print(report)
    print(f"\nSaved to {args.output} and {args.json_output}")


if __name__ == "__main__":
    main()
