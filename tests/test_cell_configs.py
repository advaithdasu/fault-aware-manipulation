from study.cell.train import load_config


def test_base_configs_merge():
    peg, aware = load_config("configs/cell/train.yaml"), load_config("configs/cell/train_aware.yaml")
    pull = load_config("configs/cell/train_connector_pull.yaml")
    assert peg["faults"] is None and aware["rsl_rl"] == peg["rsl_rl"]
    assert "base" not in pull and pull["task"] == "connector" and pull["iterations"] == 100
    assert pull["faults"] == aware["faults"]
    assert pull["rsl_rl"]["algorithm"] == peg["rsl_rl"]["algorithm"]
    assert pull["rsl_rl"]["obs_groups"]["critic"] == ["critic", "pull", "latch"]
