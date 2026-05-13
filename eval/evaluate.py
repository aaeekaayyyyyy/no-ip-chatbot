"""Run evaluation for the No-IP RAG chatbot over benchmark questions."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chain import ask
from src.config import EVAL_RESULTS_DIR, ensure_directories


TEST_DATA = Path(__file__).resolve().parent / "test_questions.json"


def _load_questions() -> list[dict]:
    if not TEST_DATA.exists():
        raise FileNotFoundError(f"Missing evaluation dataset: {TEST_DATA}")
    return json.loads(TEST_DATA.read_text(encoding="utf-8"))


def _simple_overlap(answer: str, expected: str) -> float:
    answer_tokens = set(answer.lower().split())
    expected_tokens = set(expected.lower().split())
    if not expected_tokens:
        return 0.0
    return len(answer_tokens.intersection(expected_tokens)) / len(expected_tokens)


def _run_predictions(records: list[dict]) -> list[dict]:
    outputs: list[dict] = []
    for row in records:
        result = ask(row["question"])
        contexts = [c["text"] for c in result.get("retrieved_chunks", [])]
        outputs.append(
            {
                "id": row["id"],
                "question": row["question"],
                "ground_truth": row.get("ground_truth", ""),
                "answer": result.get("answer", ""),
                "contexts": contexts,
                "citations": result.get("citations", []),
                "confidence": result.get("confidence", 0.0),
                "fallback": result.get("fallback", False),
            }
        )
    return outputs


def _evaluate_with_ragas(predictions: list[dict]) -> dict | None:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except Exception:
        return None

    dataset = Dataset.from_dict(
        {
            "question": [p["question"] for p in predictions],
            "answer": [p["answer"] for p in predictions],
            "contexts": [p["contexts"] for p in predictions],
            "ground_truth": [p["ground_truth"] for p in predictions],
        }
    )
    scores = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    return dict(scores)


def _heuristic_scores(predictions: list[dict]) -> dict:
    faithfulness_like = mean(
        1.0 if p["citations"] else 0.0
        for p in predictions
    )
    relevancy_like = mean(_simple_overlap(p["answer"], p["ground_truth"]) for p in predictions)
    context_precision_like = mean(
        1.0 if p["contexts"] else 0.0
        for p in predictions
    )
    context_recall_like = mean(
        min(1.0, len(p["contexts"]) / 3.0)
        for p in predictions
    )
    fallback_rate = mean(1.0 if p["fallback"] else 0.0 for p in predictions)
    return {
        "faithfulness": round(faithfulness_like, 4),
        "answer_relevancy": round(relevancy_like, 4),
        "context_precision": round(context_precision_like, 4),
        "context_recall": round(context_recall_like, 4),
        "fallback_rate": round(fallback_rate, 4),
        "note": "Heuristic fallback metrics used because RAGAS was unavailable.",
    }


def main() -> None:
    ensure_directories()
    records = _load_questions()
    predictions = _run_predictions(records)
    ragas_scores = _evaluate_with_ragas(predictions)
    scores = ragas_scores if ragas_scores is not None else _heuristic_scores(predictions)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_file = EVAL_RESULTS_DIR / f"eval_{timestamp}.json"
    output_file.write_text(
        json.dumps({"scores": scores, "predictions": predictions}, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(f"Evaluation complete. Results written to {output_file}")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
