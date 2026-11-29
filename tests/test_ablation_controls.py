import json

import numpy as np
from _fake_models import FakeEsmModel, FakeEsmTokenizer

from biointerp.experiments import ablation_controls as exp


def test_main_runs_small_condition_matrix(monkeypatch, tmp_path):
    n, features = 40, 24
    rng = np.random.default_rng(0)
    npz = tmp_path / "features.npz"
    np.savez(
        npz,
        cett=rng.normal(size=(n, features)).astype(np.float16),
        correct=np.arange(n) % 2 == 0,
        protein=np.arange(n),
        position=np.full(n, 5),
    )
    fasta = tmp_path / "seqs.fasta"
    fasta.write_text("".join(f">seq{i}\nACDEFGHIKLMNPQRSTVWY\n" for i in range(n)))
    assignments = tmp_path / "assignments.tsv"
    lines = ["id\tcluster\tsplit"]
    for i in range(n):
        lines.append(f"seq{i}\tseq{i}\t{'train' if i < 30 else 'test'}")
    assignments.write_text("\n".join(lines) + "\n")
    out = tmp_path / "ablation.json"

    model = FakeEsmModel(hidden=8, intermediate=12, n_layers=2).eval()
    tokenizer = FakeEsmTokenizer()
    monkeypatch.setattr(exp, "load_model", lambda *a, **k: (model, tokenizer, "cpu"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "ablation",
            "--npz",
            str(npz),
            "--fasta",
            str(fasta),
            "--assignments",
            str(assignments),
            "--calib-n",
            "8",
            "--eval-n",
            "8",
            "--k",
            "3",
            "--draws",
            "2",
            "--batch-size",
            "4",
            "--out",
            str(out),
            "--figure",
            str(tmp_path / "ablation.png"),
        ],
    )

    exp.main()

    result = json.loads(out.read_text())
    assert result["k"] == 3
    assert len(result["conditions"]) == 5
    assert "accuracy_top_drop" in result["summary"]
    assert "accuracy_random_p95_drop" in result["summary"]
    assert "metrics_supported" in result["summary"]
    assert (tmp_path / "ablation.json").exists()
    assert "meta" in result


def test_batch_size_does_not_change_ablation_conditions(monkeypatch, tmp_path):
    n, features = 40, 24
    rng = np.random.default_rng(1)
    npz = tmp_path / "features.npz"
    np.savez(
        npz,
        cett=rng.normal(size=(n, features)).astype(np.float16),
        correct=np.arange(n) % 2 == 0,
        protein=np.arange(n),
        position=np.full(n, 5),
    )
    fasta = tmp_path / "seqs.fasta"
    fasta.write_text("".join(f">seq{i}\nACDEFGHIKLMNPQRSTVWY\n" for i in range(n)))
    assignments = tmp_path / "assignments.tsv"
    lines = ["id\tcluster\tsplit"]
    for i in range(n):
        lines.append(f"seq{i}\tseq{i}\t{'train' if i < 30 else 'test'}")
    assignments.write_text("\n".join(lines) + "\n")

    model = FakeEsmModel(hidden=8, intermediate=12, n_layers=2).eval()
    tokenizer = FakeEsmTokenizer()
    monkeypatch.setattr(exp, "load_model", lambda *a, **k: (model, tokenizer, "cpu"))

    results = []
    for batch in (1, 4):
        out = tmp_path / f"ablation_b{batch}.json"
        monkeypatch.setattr(
            "sys.argv",
            [
                "ablation",
                "--npz",
                str(npz),
                "--fasta",
                str(fasta),
                "--assignments",
                str(assignments),
                "--calib-n",
                "8",
                "--eval-n",
                "8",
                "--k",
                "3",
                "--draws",
                "2",
                "--batch-size",
                str(batch),
                "--out",
                str(out),
            ],
        )
        exp.main()
        results.append(json.loads(out.read_text()))

    left, right = results
    for a, b in zip(left["conditions"], right["conditions"]):
        assert a["condition"] == b["condition"]
        assert a["accuracy"] == b["accuracy"]
        assert a["p_true"] == b["p_true"]
    assert left["summary"] == right["summary"]
