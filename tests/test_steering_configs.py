from pathlib import Path

import yaml

from biointerp.runner import build_argv, load_config, run_grid
from biointerp.steering import parse_conditions

PILOT = Path("conf/steering/plddt_pilot.yaml")
FULL = Path("conf/steering/plddt_full.yaml")


def _conditions(path: Path):
    return parse_conditions(yaml.safe_load(path.read_text()) or {})


def _flag_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_plddt_pilot_design_is_complete():
    conditions = _conditions(PILOT)
    assert [condition.name for condition in conditions] == [
        "baseline",
        "true_0.1",
        "true_0.3",
        "true_0.5",
        "true_neg_0.3",
        "random_dir",
        "random_neurons",
    ]
    cfg = load_config("steering_plddt_pilot")
    argv = build_argv(cfg)
    assert "--model-key" not in argv
    assert _flag_value(argv, "--conditions") == "conf/steering/plddt_pilot.yaml"
    assert _flag_value(argv, "--evaluator") == "plddt"
    assert _flag_value(argv, "--eval-seqs") == "10"
    assert _flag_value(argv, "--gen-batch-size") == "10"
    assert _flag_value(argv, "--gen-model-key") == "protgpt2"


def test_plddt_full_design_is_complete():
    conditions = _conditions(FULL)
    assert len(conditions) == 7
    cfg = load_config("steering_plddt_full")
    argv = build_argv(cfg)
    assert _flag_value(argv, "--conditions") == "conf/steering/plddt_full.yaml"
    assert _flag_value(argv, "--calib-seqs") == "12"
    assert _flag_value(argv, "--eval-seqs") == "30"


def test_plddt_pilot_grid_runs_three_seeds():
    results = run_grid("conf/grids/steering_plddt_pilot.yaml", dry_run=True)
    assert len(results) == 3
    seeds = [_flag_value(result["cmd"], "--seed") for result in results]
    assert seeds == ["0", "1", "2"]
