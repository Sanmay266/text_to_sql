"""Evaluation metrics for text-to-SQL."""

import json
import sqlparse
from model import TextToSQL


def normalize_sql(sql: str) -> str:
    """Normalize SQL for comparison."""
    return sqlparse.format(
        sql.strip().lower(),
        strip_comments=True,
        strip_whitespace=True
    )


def exact_match(pred: str, target: str) -> bool:
    """Check if predicted SQL exactly matches target."""
    return normalize_sql(pred) == normalize_sql(target)


def execution_accuracy(pred: str, target: str, db_conn=None) -> bool:
    """Check if predicted SQL produces same results as target."""
    if db_conn is None:
        return False
    try:
        pred_result = db_conn.execute(pred).fetchall()
        target_result = db_conn.execute(target).fetchall()
        return pred_result == target_result
    except Exception:
        return False


def evaluate(model: TextToSQL, test_data: list[dict]) -> dict:
    """Evaluate model on test data."""
    exact_matches = 0
    total = len(test_data)
    
    for item in test_data:
        pred = model.predict(item["question"])
        if exact_match(pred, item["sql"]):
            exact_matches += 1
    
    return {
        "exact_match_accuracy": exact_matches / total if total > 0 else 0,
        "total_samples": total,
        "correct": exact_matches
    }


def main():
    """Run evaluation."""
    model = TextToSQL()
    
    with open("../data/val.json") as f:
        test_data = json.load(f)
    
    results = evaluate(model, test_data)
    print("Evaluation Results:")
    print(f"  Exact Match Accuracy: {results['exact_match_accuracy']:.2%}")
    print(f"  Correct: {results['correct']}/{results['total_samples']}")


if __name__ == "__main__":
    main()
