"""build_trainer seeds torch from cfg.seed, so the crosscoder init is reproducible.

build_llms, build_model_hookpoint_dataloader, build_wandb_run and get_device are stubbed
(CPU, d_model 32, 2 hookpoints, 64 latents). Two build_trainer calls with seed 7 must give
equal weights even when an unrelated manual_seed runs in between; seed 7 and seed 8 must
give different encoder weights.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from crosscode.trainers.config_common import (
    ActivationsHarvesterConfig,
    DataConfig,
    LLMConfig,
    WandbConfig,
)
from crosscode.trainers.topk_crosscoder import run
from crosscode.trainers.topk_crosscoder.config import (
    TopKAcausalCrosscoderExperimentConfig,
    TopKCrosscoderConfig,
    TopKTrainConfig,
)

D_MODEL, N_LATENTS, K, B = 32, 64, 4, 8
HOOKPOINTS = ["blocks.7.hook_resid_post", "blocks.16.hook_resid_post"]


class _StubLlm:
    """Not a T5EncoderModel, so run.py reads the d_model from .cfg (isinstance check in run.py)."""

    def __init__(self):
        self.cfg = SimpleNamespace(d_model=D_MODEL)


class _StubDataloader:
    def __init__(self, hookpoints: list[str]):
        self.n_models, self.hookpoints = 1, hookpoints
        self.n_hookpoints = len(hookpoints)

    def get_scaling_factors(self) -> torch.Tensor:
        return torch.ones(self.n_models, self.n_hookpoints)


class _StubRun:
    id = "stub"

    def __init__(self):
        self.summary: dict = {}

    def log(self, *args, **kwargs): ...

    def finish(self, *args, **kwargs): ...


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(run, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(run, "build_llms", lambda *args, **kwargs: [_StubLlm()])
    monkeypatch.setattr(run, "build_wandb_run", lambda *args, **kwargs: _StubRun())
    monkeypatch.setattr(
        run, "build_model_hookpoint_dataloader", lambda **kwargs: _StubDataloader(kwargs["hookpoints"])
    )


def _cfg(seed: int, base_save_dir: Path) -> TopKAcausalCrosscoderExperimentConfig:
    return TopKAcausalCrosscoderExperimentConfig(
        seed=seed,
        base_save_dir=str(base_save_dir),
        experiment_name=f"seeded-{seed}",
        wandb=WandbConfig(entity="test", project="test", mode="disabled"),
        data=DataConfig(
            activations_harvester=ActivationsHarvesterConfig(
                llms=[LLMConfig(name="stub")], harvesting_batch_size=8
            )
        ),
        crosscoder=TopKCrosscoderConfig(n_latents=N_LATENTS, k=K),
        train=TopKTrainConfig(batch_size=B, num_steps=10, log_every_n_steps=10, topk_style="batch_topk"),
        hookpoints=HOOKPOINTS,
    )


def test_build_trainer_is_seeded(stubbed, tmp_path: Path):
    # The unrelated manual_seed before each build must not leak into the init:
    # only cfg.seed may decide the weights.
    torch.manual_seed(1234)
    first = run.build_trainer(_cfg(7, tmp_path / "a"))
    torch.manual_seed(987654)
    second = run.build_trainer(_cfg(7, tmp_path / "b"))
    for (name, w1), (_, w2) in zip(first.model.named_parameters(), second.model.named_parameters()):
        assert torch.equal(w1, w2), f"param {name} differs between equal-seed builds"

    torch.manual_seed(424242)
    other = run.build_trainer(_cfg(8, tmp_path / "c"))
    assert not torch.equal(first.model.W_enc_MPDL, other.model.W_enc_MPDL), "seed 7 and 8 gave the same encoder"
