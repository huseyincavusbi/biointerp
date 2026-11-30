import time

import numpy as np

from biointerp.experiments import generative_foldability as foldability


def test_fold_many_throttles_starts(monkeypatch):
    calls = []

    def fake_fold(sequence, client):
        calls.append(time.monotonic())
        return np.full(len(sequence), float(ord(sequence[0])), dtype=float)

    monkeypatch.setattr(foldability, "fold_plddt", fake_fold)
    sequences = ["A", "C", "D"]
    results = foldability.fold_many(sequences, client=object(), workers=3, max_per_minute=600)

    assert len(results) == 3
    assert [float(result[0]) for result in results] == [float(ord(seq[0])) for seq in sequences]
    gaps = np.diff(calls)
    assert gaps.min() >= 0.08
