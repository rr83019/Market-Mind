# tests/test_deduplication_agent_and_metrics.py
import pytest
from src.agents.deduplicate.deduplication_agent import DeduplicationAgent

def test_evaluate_accuracy_perfect_and_none():
    agent = DeduplicationAgent.__new__(DeduplicationAgent)
    # inject a dummy logger to avoid init side-effects
    agent.logger = type("L", (), {"info": lambda *a, **k: None})

    # Perfect match: same clusters
    gt = [["a", "b"], ["c"]]
    pred = [["b", "a"], ["c"]]
    metrics = DeduplicationAgent.evaluate_accuracy(agent, gt, pred)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0

    # No matches: everything singleton predicted different
    gt2 = [["a", "b"]]
    pred2 = [["a"], ["b"]]
    metrics2 = DeduplicationAgent.evaluate_accuracy(agent, gt2, pred2)
    # precision 0, recall 0
    assert metrics2["precision"] == 0.0
    assert metrics2["recall"] == 0.0
    assert metrics2["f1_score"] == 0.0

