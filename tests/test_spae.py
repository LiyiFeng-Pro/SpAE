"""用小矩阵检查 SpAE 的坐标顺序、损失、选模和旧权重兼容性。"""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

import learner as ln
from lattice import CONFIG
from learner import experiment, load_spae, spae_loss, train_spae
from learner.nn import SymplecticityPreservingAutoencoder
from learner.spae import _validation_loss


def test_truncation_matches_projection_and_gradient():
    # 放大剪切项使变换明显偏离恒等映射。直接截断原始输入应当给出不同结果。
    torch.manual_seed(6)
    model = SymplecticityPreservingAutoencoder(8, 4, 3, 5, "tanh").double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.5)
    x = torch.randn(7, 8, dtype=torch.float64)
    y = model.transform(x)
    projection = torch.diag(x.new_tensor([1, 1, 0, 0, 1, 1, 0, 0]))
    torch.testing.assert_close(model.encode(x), y[:, [0, 1, 4, 5]])
    torch.testing.assert_close(model(x), model.inverse_transform(y @ projection))
    torch.testing.assert_close(model.inverse_transform(y), x)

    expected = torch.linalg.matrix_norm(y - y @ projection, ord="fro")
    actual = spae_loss(model, x, "truncation")
    torch.testing.assert_close(actual, expected)
    assert not torch.isclose(actual, torch.linalg.matrix_norm(x - model(x)))
    torch.testing.assert_close(
        torch.autograd.grad(actual, tuple(model.parameters())),
        torch.autograd.grad(expected, tuple(model.parameters())),
    )
    torch.testing.assert_close(spae_loss(model, x), (model(x) - x).square().mean())


def test_zero_truncation_has_finite_gradient():
    model = SymplecticityPreservingAutoencoder(6, 2, 2, 4, "tanh")
    loss = spae_loss(model, torch.zeros(3, 6), "truncation")
    assert loss.item() == 0
    loss.backward()
    for parameter in model.parameters():
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    "objective, metric",
    [("reconstruction", "reconstruction_mse"), ("truncation", "truncation_fro")],
)
def test_training_and_selection(tmp_path, objective, metric):
    rng = np.random.default_rng(123)
    train = rng.normal(size=(3, 7, 6))
    validation = rng.normal(size=(1, 7, 6))
    config = dict(
        CONFIG["spae"],
        latent_dimension=2,
        layers=2,
        width=5,
        batch_size=4,
        iterations=4,
        validation_interval=1,
        loss=objective,
    )
    result = train_spae(train, validation, config, seed=3, device="cpu", output_dir=tmp_path)
    model, checkpoint = load_spae(tmp_path / "model_best.pt")
    metadata = json.loads((tmp_path / "training_metadata.json").read_text(encoding="utf-8"))
    assert checkpoint["loss"] == metadata["loss"] == metric
    assert checkpoint["model_config"]["loss"] == objective
    best = min(result.history, key=lambda row: row[f"validation_{metric}"])
    assert result.best_iteration == checkpoint["iteration"] == best["iteration"]
    assert result.best_validation_loss == best[f"validation_{metric}"]
    assert result.best_validation_loss == metadata[f"best_validation_{metric}"]
    assert f"train_{metric}" in best

    # 七个快照分成 3 + 3 + 1。验证值必须等于全体快照一次计算的目标。
    rows = validation[0]
    expected = spae_loss(model, torch.tensor(rows, dtype=torch.float32), objective).item()
    batched = _validation_loss(model, rows, torch.device("cpu"), 3, objective)
    assert batched == pytest.approx(expected)
    assert result.best_validation_loss == pytest.approx(expected)
    torch.testing.assert_close(model.state_dict(), result.model.state_dict(), rtol=0, atol=0)


def test_old_config_and_checkpoint(tmp_path):
    assert ln.nn.SymplecticityPreservingAutoencoder is ln.SymplecticityPreservingAutoencoder
    config = dict(CONFIG["spae"], latent_dimension=2, iterations=2, layers=2, width=5)
    config.pop("loss")
    data = np.random.default_rng(8).normal(size=(3, 5, 6))
    old = train_spae(data[:2], data[2:], config, seed=7, device="cpu", output_dir=tmp_path)
    explicit = train_spae(
        data[:2],
        data[2:],
        {**config, "loss": "reconstruction"},
        seed=7,
        device="cpu",
        output_dir=tmp_path / "explicit",
    )
    assert old.history == explicit.history
    assert "loss" not in config
    # 旧文件可能只保存网络参数和配置。输入维数可由第一层的 kernel 还原。
    state = old.model.state_dict()
    assert set(state) == {
        f"layers.{i}.{name}" for i in range(2) for name in ("kernel", "amplitude", "bias")
    }
    torch.save(
        {"method": "SpAE", "model_state": state, "model_config": config}, tmp_path / "old.pt"
    )
    loaded, _ = load_spae(tmp_path / "old.pt")
    torch.testing.assert_close(loaded.state_dict(), explicit.model.state_dict(), rtol=0, atol=0)


def test_cli_override_and_output_paths(monkeypatch):
    # 只检查命令行解析和配置传递。避免在单元测试中启动完整的晶格实验。
    config = deepcopy(CONFIG)
    config["spae"]["loss"] = "truncation"
    calls = []

    def capture(settings, output, **kwargs):
        calls.append(settings["spae"]["loss"])
        return output

    monkeypatch.setattr(experiment, "run_experiment", capture)
    original = experiment.run_cli(config, ["--spae-loss", "reconstruction"])
    paper = experiment.run_cli(config, [])
    assert calls == ["reconstruction", "truncation"]
    assert original == Path("outputs/lattice_paper_spae_hnn_train")
    assert paper == original.with_name(original.name + "_truncation")
    with pytest.raises(SystemExit):
        experiment.run_cli(config, ["--spae-loss", "unknown"])


def test_invalid_loss_fails_before_data_generation(tmp_path):
    config = deepcopy(CONFIG)
    config["spae"]["loss"] = "other"
    with pytest.raises(ValueError, match="SpAE loss"):
        experiment.run_experiment(config, tmp_path, mode="smoke")
    assert not list(tmp_path.iterdir())
