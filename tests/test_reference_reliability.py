import numpy as np

from scripts.run_reference_reliability_audit import agreement_metrics


def test_agreement_metrics_perfect_readers() -> None:
    labels = np.array([0, 0, 1, 1])
    metrics = agreement_metrics(labels, labels)
    assert metrics["agreement"] == 1
    assert metrics["cohen_kappa"] == 1
    assert metrics["positive_agreement"] == 1
    assert metrics["negative_agreement"] == 1
