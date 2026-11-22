import fire
import torch
from transformers import T5EncoderModel

from crosscode.data.activations_dataloader import build_model_hookpoint_dataloader
from crosscode.llms import build_llms
from crosscode.log import logger
from crosscode.models import AnthropicTransposeInit, DataPointInit, ModelHookpointAcausalCrosscoder, TopkActivation
from crosscode.models.activations.topk import BatchTopkActivation, GroupMaxActivation
from crosscode.trainers.base_trainer import run_exp
from crosscode.trainers.topk_crosscoder.config import TopKAcausalCrosscoderExperimentConfig
from crosscode.trainers.topk_crosscoder.trainer import TopKStyleAcausalCrosscoderTrainer
from crosscode.trainers.utils import build_wandb_run
from crosscode.utils import get_device


def build_trainer(cfg: TopKAcausalCrosscoderExperimentConfig) -> TopKStyleAcausalCrosscoderTrainer:
    device = get_device()

    # Chunked-resume: if resuming, load the previous chunk's frozen norm scaling
    # factors up front so the dataloader reuses them instead of re-estimating
    # (every chunk must normalize identically). The model/optimizer/step state is
    # restored after the trainer is built (see below).
    resume_from = cfg.train.resume_from
    frozen_norm_MP = None
    resume_wandb_id = None
    if resume_from is not None:
        logger.info(f"Resume requested from {resume_from}; loading frozen norm + wandb run id.")
        frozen_norm_MP = TopKStyleAcausalCrosscoderTrainer.load_norm_scaling_factors(resume_from)
        resume_wandb_id = TopKStyleAcausalCrosscoderTrainer.load_wandb_run_id(resume_from)
        logger.info(f"Will resume wandb run id: {resume_wandb_id}")

    llms = build_llms(
        cfg.data.activations_harvester.llms,
        cfg.cache_dir,
        device,
        inferenced_type=cfg.data.activations_harvester.inference_dtype,
    )

    match cfg.train.topk_style:
        case "topk":
            cc_act = TopkActivation(k=cfg.crosscoder.k)
        case "batch_topk":
            cc_act = BatchTopkActivation(k_per_example=cfg.crosscoder.k)
        case "groupmax":
            cc_act = GroupMaxActivation(k_groups=cfg.crosscoder.k, latents_size=cfg.crosscoder.n_latents)

    d_model = llms[0].config.d_model if isinstance(llms[0], T5EncoderModel) else llms[0].cfg.d_model

    dataloader = build_model_hookpoint_dataloader(
        cfg=cfg.data,
        llms=llms,
        hookpoints=cfg.hookpoints,
        batch_size=cfg.train.minibatch_size(),
        cache_dir=cfg.cache_dir,
        norm_scaling_factors_MP=frozen_norm_MP,
    )

    # The data order uses its own random.Random(seed) (data/shuffle.py), so this seeds only the init.
    torch.manual_seed(cfg.seed)
    logger.info(f"torch.manual_seed({cfg.seed}) for the crosscoder initialization")

    if resume_from is not None:
        # Weights are overwritten by load_train_state below, so skip the
        # (dataloader-consuming) data-point init and use the cheap transpose init.
        logger.info("Resuming: using AnthropicTransposeInit (weights will be overwritten).")
        init_strategy = AnthropicTransposeInit(dec_init_norm=cfg.crosscoder.dec_init_norm)
    elif cfg.crosscoder.init_strategy == "data_point_init":
        logger.info("Initializing with DPI")
        # Gather data points equal to n_latents
        data_points_list = []
        n_collected = 0
        for batch in dataloader:
            acts = batch.activations_BMPD
            data_points_list.append(acts)
            n_collected += acts.shape[0]
            if n_collected >= cfg.crosscoder.n_latents:
                break

        all_data_points = torch.cat(data_points_list, dim=0)
        # Randomly sample exactly n_latents points
        indices = torch.randperm(all_data_points.shape[0])[: cfg.crosscoder.n_latents]
        data_points = all_data_points[indices].to(device)

        init_strategy = DataPointInit(
            data_points=data_points,
            datapoint_scale=cfg.crosscoder.datapoint_scale,
            dec_init_norm=cfg.crosscoder.dec_init_norm,
        )
    else:
        init_strategy = AnthropicTransposeInit(dec_init_norm=cfg.crosscoder.dec_init_norm)

    crosscoder = ModelHookpointAcausalCrosscoder(
        n_models=len(llms),
        n_hookpoints=len(cfg.hookpoints),
        d_model=d_model,
        n_latents=cfg.crosscoder.n_latents,
        init_strategy=init_strategy,
        activation_fn=cc_act,
        use_encoder_bias=cfg.crosscoder.use_encoder_bias,
        use_decoder_bias=cfg.crosscoder.use_decoder_bias,
    )

    crosscoder = crosscoder.to(device)

    if cfg.train.k_aux is None:
        cfg.train.k_aux = d_model // 2
        logger.info(f"defaulting to k_aux={cfg.train.k_aux} for crosscoder (({d_model=}) // 2)")

    wandb_run = build_wandb_run(cfg, resume_id=resume_wandb_id)

    trainer = TopKStyleAcausalCrosscoderTrainer(
        cfg=cfg.train,
        activations_dataloader=dataloader,
        model=crosscoder,
        wandb_run=wandb_run,
        device=device,
        save_dir=cfg.save_dir,
    )

    if resume_from is not None:
        # Restore model weights, optimizer, global step/epoch/token counters and
        # firing-tracker state so the next chunk continues seamlessly.
        trainer.load_train_state(resume_from)

    return trainer


if __name__ == "__main__":
    logger.info("Starting...")
    fire.Fire(run_exp(build_trainer, TopKAcausalCrosscoderExperimentConfig))
