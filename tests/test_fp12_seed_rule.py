"""The FP-12 seed rule of topk_layerwise_sae: every (replicate, layer) gets its own stream.

sae_init_seed checks the formula. build_layerwise (with the stubs of test_crosscoder_seed) checks
the effect: the layer-16 SAE is the same in the jobs [7, 16] and [16] with one cfg.seed, the
layers 7 and 16 and the seeds 1 and 2 give different weights, duplicates raise, and the two FP-12
configs parse with the config class of their trainer.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from crosscode.trainers.config_common import (
    ActivationsHarvesterConfig,
    DataConfig,
    LLMConfig,
    WandbConfig,
)
from crosscode.trainers.topk_crosscoder import run as crosscoder_run
from crosscode.trainers.topk_crosscoder.config import TopKCrosscoderConfig, TopKTrainConfig
from crosscode.trainers.topk_layerwise_sae import run as layerwise_run
from crosscode.trainers.topk_layerwise_sae.run import sae_init_seed

D_MODEL, N_LATENTS, K, B = 32, 64, 4, 8
HP7, HP16 = "encoder.blocks.7.hook_resid_post", "encoder.blocks.16.hook_resid_post"
REPO_ROOT = Path(__file__).resolve().parent.parent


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
    summary: dict = {}

    def log(self, *args, **kwargs): ...

    def finish(self, *args, **kwargs): ...


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(layerwise_run, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(layerwise_run, "build_llms", lambda *args, **kwargs: [_StubLlm()])
    monkeypatch.setattr(layerwise_run, "build_wandb_run", lambda *args, **kwargs: _StubRun())
    monkeypatch.setattr(
        layerwise_run,
        "build_model_hookpoint_dataloader",
        lambda **kwargs: _StubDataloader(kwargs["hookpoints"]),
    )


def _cfg(seed: int, hookpoints: list[str], save_dir: Path):
    return layerwise_run.TopKAcausalCrosscoderExperimentConfig(
        seed=seed,
        base_save_dir=str(save_dir),
        experiment_name="fp12-test",
        wandb=WandbConfig(entity="test", project="test", mode="disabled"),
        data=DataConfig(
            activations_harvester=ActivationsHarvesterConfig(
                llms=[LLMConfig(name="stub")], harvesting_batch_size=8
            )
        ),
        crosscoder=TopKCrosscoderConfig(n_latents=N_LATENTS, k=K),
        train=TopKTrainConfig(batch_size=B, num_steps=10, log_every_n_steps=10, topk_style="batch_topk"),
        hookpoints=hookpoints,
    )


def test_sae_init_seed_formula():
    assert sae_init_seed(1, HP7) == 1007
    assert sae_init_seed(2, HP16) == 2016
    with pytest.raises(ValueError, match="no block number"):
        sae_init_seed(1, "encoder.hook_resid_post")


def test_layer_init_does_not_depend_on_the_job_position(stubbed, tmp_path):
    _, pair = layerwise_run.build_layerwise(_cfg(1, [HP7, HP16], tmp_path / "pair"))
    _, single = layerwise_run.build_layerwise(_cfg(1, [HP16], tmp_path / "single"))
    for (name, w16), (_, w_alone) in zip(pair[1].model.named_parameters(), single[0].model.named_parameters()):
        assert torch.equal(w16, w_alone), f"layer-16 param {name} differs when the job also trains layer 7"
    assert not torch.equal(pair[0].model.W_dec_LMPD, pair[1].model.W_dec_LMPD), "layers 7 and 16 share a stream"


def test_duplicate_hookpoints_raise(stubbed, tmp_path):
    with pytest.raises(ValueError, match="duplicates"):
        layerwise_run.build_layerwise(_cfg(1, [HP16, HP16], tmp_path / "dup"))


def test_different_base_seeds_give_different_inits(stubbed, tmp_path):
    _, first = layerwise_run.build_layerwise(_cfg(1, [HP16], tmp_path / "s1"))
    _, second = layerwise_run.build_layerwise(_cfg(2, [HP16], tmp_path / "s2"))
    assert not torch.equal(first[0].model.W_enc_MPDL, second[0].model.W_enc_MPDL), "seeds 1 and 2 share a stream"


@pytest.mark.parametrize(
    ("config_name", "cfg_cls"),
    [
        ("training_config_fp12_sae.yaml", layerwise_run.TopKAcausalCrosscoderExperimentConfig),
        ("training_config_fp12_crosscoder.yaml", crosscoder_run.TopKAcausalCrosscoderExperimentConfig),
    ],
)
def test_fp12_configs_parse(config_name, cfg_cls):
    with open(REPO_ROOT / config_name) as f:
        cfg = cfg_cls(**yaml.safe_load(f))
    assert cfg.seed == 1
    assert len(cfg.hookpoints) == 24
    assert cfg.train.num_steps == 2_199_187
