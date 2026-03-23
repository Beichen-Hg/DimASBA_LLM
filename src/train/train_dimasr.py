"""Training loop for DimABSA2026 Subtask 1 (DimASR): aspect-level VA regression."""
import torch
import numpy as np
from pathlib import Path
from src.utils.seed import set_seed
from src.utils.io import make_run_dir, save_config, save_metrics
from src.utils.logging import get_logger, add_file_handler
from src.utils.device import setup_device
from src.models.encoder import build_encoder
from src.models.heads import VAUncertaintyHead, build_va_head
from src.models.losses import va_loss, gaussian_nll_va, sigma_weights, teacher_va_distill_loss, synthetic_uncertainty_loss, sup_con_loss, variance_preservation_loss, slope_alignment_loss, rdrop_loss, sample_mixup_lambda, mixup_data, contrastive_regression_loss, distribution_matching_loss, moment_matching_loss
from src.methods.D37_variance.variance_regularization import variance_regularization_loss
from src.methods.D37_variance.quantile_regression import multi_quantile_loss
from src.data.dimabsa2026 import load_splits
from src.data.sample_keys import make_sample_key, legacy_sample_key
from src.data.datamodule import build_dimasr_dataloader, render_dimasr_input
from src.train.llm_repr import apply_feature_fusion, setup_llm_repr
from src.eval.metrics_va import rmse_v, rmse_a, rmse_va, pcc_v, pcc_a
from src.eval.writer_va import write_predictions

logger = get_logger(__name__)


def teacher_weight_schedule(epoch: int, base_weight: float,
                            warmup_epochs: int = 0,
                            ramp_epochs: int = 0) -> float:
    """Compute effective teacher loss weight for a given epoch.

    - epoch < warmup_epochs → 0
    - warmup_epochs <= epoch < warmup_epochs + ramp_epochs → linear ramp
    - epoch >= warmup_epochs + ramp_epochs → base_weight
    """
    if epoch < warmup_epochs:
        return 0.0
    if ramp_epochs > 0:
        elapsed = epoch - warmup_epochs
        if elapsed < ramp_epochs:
            return base_weight * (elapsed + 1) / ramp_epochs
    return base_weight


def resolve_teacher_loss_mode(teacher_cfg: dict) -> str:
    """Resolve canonical teacher loss mode with legacy key fallback."""
    if "loss_mode" in teacher_cfg:
        return teacher_cfg["loss_mode"]
    return teacher_cfg.get("mode", "mse")


def _load_pretrain_checkpoint(ckpt_path: Path, encoder, va_head, device,
                             fusion_module=None, ordinal_head=None) -> str:
    """Load a pretrain checkpoint and report which modules were restored."""
    ckpt = torch.load(ckpt_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"], strict=False)

    fusion_loaded = False
    if fusion_module is not None and "fusion" in ckpt:
        try:
            fusion_module.load_state_dict(ckpt["fusion"])
            fusion_loaded = True
        except RuntimeError:
            fusion_loaded = False

    try:
        va_head.load_state_dict(ckpt["va_head"])
    except RuntimeError:
        return "encoder_fusion_only" if fusion_loaded else "encoder_only"

    if ordinal_head is None:
        return "encoder_fusion_va" if fusion_loaded else "encoder_va"

    if "ordinal_head" not in ckpt:
        return "encoder_fusion_va_missing_ordinal" if fusion_loaded else "encoder_va_missing_ordinal"

    try:
        ordinal_head.load_state_dict(ckpt["ordinal_head"])
    except RuntimeError:
        return "encoder_fusion_va_ordinal_mismatch" if fusion_loaded else "encoder_va_ordinal_mismatch"
    return "encoder_fusion_va_ordinal" if fusion_loaded else "encoder_va_ordinal"


def _build_checkpoint_data(encoder, va_head, fusion_module=None, ordinal_head=None) -> dict:
    """Build checkpoint payload for the current training run."""
    ckpt_data = {"encoder": encoder.state_dict(), "va_head": va_head.state_dict()}
    if fusion_module is not None:
        ckpt_data["fusion"] = fusion_module.state_dict()
    if ordinal_head is not None:
        ckpt_data["ordinal_head"] = ordinal_head.state_dict()
    return ckpt_data


def train_dimasr(cfg: dict) -> dict:
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = setup_device(cfg.get("device", "auto"))
    run_dir = make_run_dir(tag=cfg.get("tag", "dimasr"), seed=seed)
    save_config(cfg, run_dir)
    add_file_handler(logger, run_dir / "stdout.log")

    # Load data
    splits = load_splits(cfg)
    train_data = splits["train"]
    dev_data = splits["dev"]
    test_data = splits["test"]

    if not train_data:
        logger.error("No training data found")
        return {"run_dir": str(run_dir)}

    # D9: Load synthetic data and merge with training data
    synth_cfg = cfg.get("synthetic", {})
    synth_enabled = synth_cfg.get("enabled", False)
    n_real = len(train_data)
    if synth_enabled:
        from src.data.synthetic_loader import load_synthetic_samples
        synth_path = synth_cfg.get("data_path", "")
        if synth_path:
            synth_samples = load_synthetic_samples(
                synth_path,
                max_uncertainty=synth_cfg.get("max_uncertainty", 2.0),
            )
            if synth_samples:
                train_data = train_data + synth_samples
                logger.info(f"D9: merged {len(synth_samples)} synthetic + {n_real} real "
                            f"= {len(train_data)} total training samples")

    # D11: Load auxiliary data from other languages/domains
    aux_cfg = cfg.get("auxiliary_data", {})
    if aux_cfg.get("enabled", False):
        import random
        from src.data.dimabsa2026 import load_samples, expand_to_aspect_level
        aux_sources = aux_cfg.get("sources", [])
        n_before_aux = len(train_data)
        for src_cfg in aux_sources:
            src_data_dir = src_cfg["data_dir"]
            src_train_file = src_cfg.get("train_file", "train.jsonl")
            aux_load_cfg = {
                "data_dir": src_data_dir,
                "train_file": src_train_file,
                "track": src_cfg.get("track", cfg.get("track", "B")),
                "lang": src_cfg.get("lang", "unknown"),
                "domain": src_cfg.get("domain", "unknown"),
            }
            aux_samples = load_samples(aux_load_cfg, "train")
            aux_expanded = expand_to_aspect_level(aux_samples)
            # Filter: only keep samples with gold VA
            aux_expanded = [s for s in aux_expanded if s.get("v") is not None]

            # D32: Language-level dynamic weighting via sampling
            src_weight = src_cfg.get("weight", 1.0)
            if src_weight < 1.0:
                # Downsample to achieve effective weight
                n_original = len(aux_expanded)
                n_keep = int(n_original * src_weight)
                random.seed(cfg.get("seed", 42))  # Use config seed for reproducibility
                aux_expanded = random.sample(aux_expanded, n_keep)
                logger.info(f"D32: downsampled {src_cfg.get('lang','?')}/{src_cfg.get('domain','?')} "
                            f"from {n_original} to {n_keep} (weight={src_weight})")
            elif src_weight > 1.0:
                # Oversample to achieve effective weight (cap at 3.0 to avoid overfitting)
                effective_weight = min(src_weight, 3.0)
                n_original = len(aux_expanded)
                n_target = int(n_original * effective_weight)
                random.seed(cfg.get("seed", 42))
                extra = random.choices(aux_expanded, k=n_target - n_original)
                aux_expanded = aux_expanded + extra
                logger.info(f"D32: oversampled {src_cfg.get('lang','?')}/{src_cfg.get('domain','?')} "
                            f"from {n_original} to {len(aux_expanded)} "
                            f"(cfg_weight={src_weight}, effective={effective_weight})")

            # Mark as auxiliary
            for s in aux_expanded:
                s["_is_auxiliary"] = True
            train_data = train_data + aux_expanded
            logger.info(f"D11: loaded {len(aux_expanded)} aux samples from "
                        f"{src_cfg.get('lang','?')}/{src_cfg.get('domain','?')}")
        logger.info(f"D11: total training = {len(train_data)} "
                    f"(primary={n_before_aux}, aux={len(train_data)-n_before_aux})")

    # Rehearsal: oversample primary data to maintain target domain representation
    # This prevents catastrophic forgetting in curriculum learning stages
    rehearsal_cfg = cfg.get("rehearsal", {})
    if rehearsal_cfg.get("enabled", False):
        import random
        rehearsal_weight = rehearsal_cfg.get("primary_weight", 2.0)
        primary_data = [s for s in train_data if not s.get("_is_auxiliary", False)]
        n_primary = len(primary_data)
        n_extra = int(n_primary * (rehearsal_weight - 1.0))
        if n_extra > 0:
            random.seed(cfg.get("seed", 42))
            extra = random.choices(primary_data, k=n_extra)
            train_data = train_data + extra
            logger.info(f"Rehearsal: oversampled primary {n_primary} → {n_primary + n_extra} "
                        f"(weight={rehearsal_weight}), total={len(train_data)}")

    # Build model
    encoder, tokenizer, hidden = build_encoder(cfg)
    encoder = encoder.to(device)
    use_uncertainty = cfg.get("uncertainty", False)
    head_hidden = cfg.get("head_hidden", 0)
    decoupled_cfg = cfg.get("decoupled_adapter", {})
    decoupled_enabled = decoupled_cfg.get("enabled", False)
    llm_repr_cfg = cfg.get("llm_repr", {})
    llm_repr_state = setup_llm_repr(
        llm_repr_cfg,
        train_data=train_data,
        dev_data=dev_data,
        test_data=test_data,
        hidden_dim=hidden,
        device=device,
        logger=logger,
    )
    fusion_module = llm_repr_state["fusion_module"]
    llm_train_sidecar = llm_repr_state["train_sidecar"]
    llm_dev_sidecar = llm_repr_state["dev_sidecar"]
    llm_test_sidecar = llm_repr_state["test_sidecar"]
    model_hidden = llm_repr_state["head_input_dim"]
    va_head = build_va_head(cfg, model_hidden).to(device)
    if decoupled_enabled:
        logger.info(f"D21: decoupled adapter head enabled, "
                    f"bottleneck={decoupled_cfg.get('bottleneck_dim', 128)}, "
                    f"diversity_weight={decoupled_cfg.get('diversity_weight', 0.0)}")

    # D18: optional arousal signal amplification (ordinal + ranking)
    arousal_amp_cfg = cfg.get("arousal_amplify", {})
    arousal_amp_enabled = arousal_amp_cfg.get("enabled", False)
    ordinal_head = None
    if arousal_amp_enabled:
        from src.models.heads import ArousalOrdinalHead
        from src.models.losses import ordinal_arousal_loss, arousal_rank_loss
        ordinal_boundaries = arousal_amp_cfg.get("boundaries", [4.8, 5.2, 5.5, 6.0])
        ordinal_head = ArousalOrdinalHead(
            model_hidden, n_thresholds=len(ordinal_boundaries),
            dropout=arousal_amp_cfg.get("dropout", 0.1)
        ).to(device)
        logger.info(f"D18: arousal amplification enabled, "
                    f"ordinal_weight={arousal_amp_cfg.get('ordinal_weight', 0.3)}, "
                    f"rank_weight={arousal_amp_cfg.get('rank_weight', 0.1)}, "
                    f"boundaries={ordinal_boundaries}")

    # D39: optional polarity classification auxiliary task
    polarity_cfg = cfg.get("polarity_aux", {})
    polarity_enabled = polarity_cfg.get("enabled", False)
    polarity_head = None
    if polarity_enabled:
        from src.models.heads import PolarityHead
        from src.models.losses import polarity_classification_loss
        polarity_boundaries = tuple(polarity_cfg.get("boundaries", [4.0, 6.0]))
        polarity_head = PolarityHead(
            model_hidden, n_classes=3,
            dropout=polarity_cfg.get("dropout", 0.1)
        ).to(device)
        logger.info(f"D39: polarity auxiliary enabled, "
                    f"weight={polarity_cfg.get('weight', 0.1)}, "
                    f"boundaries={polarity_boundaries}")

    # D16: optional adversarial language-invariant representation learning
    adv_cfg = cfg.get("adversarial", {})
    adv_enabled = adv_cfg.get("enabled", False)
    lang_discriminator = None
    if adv_enabled:
        from src.methods.D16_adversarial.adversarial_lang import LanguageDiscriminator
        # Build language→id mapping from training data
        unique_langs = sorted(set(s.get("lang", "unknown") for s in train_data))
        lang2id = {lang: i for i, lang in enumerate(unique_langs)}
        num_languages = len(unique_langs)
        lang_discriminator = LanguageDiscriminator(
            hidden_dim=model_hidden,
            num_languages=num_languages,
            dropout=adv_cfg.get("dropout", 0.1)
        ).to(device)
        logger.info(f"D16: adversarial training enabled with {num_languages} languages: {unique_langs}")
        logger.info(f"D16: lambda_grl={adv_cfg.get('lambda_grl', 1.0)}, "
                    f"loss_weight={adv_cfg.get('loss_weight', 0.1)}, "
                    f"warmup_epochs={adv_cfg.get('warmup_epochs', 1)}")

    # Layer 3: optional checkpoint loading (pretrain_from)
    pretrain_from = cfg.get("pretrain_from", None)
    if pretrain_from:
        ckpt_path = Path(pretrain_from) / "checkpoint.pt"
        if ckpt_path.exists():
            load_status = _load_pretrain_checkpoint(
                ckpt_path=ckpt_path,
                encoder=encoder,
                va_head=va_head,
                device=device,
                fusion_module=fusion_module,
                ordinal_head=ordinal_head if arousal_amp_enabled else None,
            )
            if load_status == "encoder_fusion_va_ordinal":
                logger.info(f"Loaded encoder + fusion + va_head + ordinal_head from {ckpt_path}")
            elif load_status == "encoder_va_ordinal":
                logger.info(f"Loaded encoder + va_head + ordinal_head from {ckpt_path}")
            elif load_status == "encoder_fusion_va_missing_ordinal":
                logger.warning(f"Checkpoint {ckpt_path} missing ordinal_head, loaded encoder + fusion + va_head only")
            elif load_status == "encoder_va_missing_ordinal":
                logger.warning(f"Checkpoint {ckpt_path} missing ordinal_head, loaded encoder + va_head only")
            elif load_status == "encoder_fusion_va_ordinal_mismatch":
                logger.warning(f"Checkpoint {ckpt_path} ordinal_head mismatch, loaded encoder + fusion + va_head only")
            elif load_status == "encoder_va_ordinal_mismatch":
                logger.warning(f"Checkpoint {ckpt_path} ordinal_head mismatch, loaded encoder + va_head only")
            elif load_status == "encoder_fusion_va":
                logger.info(f"Loaded encoder + fusion + va_head from {ckpt_path}")
            elif load_status == "encoder_va":
                logger.info(f"Loaded encoder + va_head from {ckpt_path}")
            elif load_status == "encoder_fusion_only":
                logger.warning(f"va_head architecture mismatch, loaded encoder + fusion only from {ckpt_path}")
            else:
                logger.warning(f"va_head architecture mismatch, loaded encoder only from {ckpt_path}")
        else:
            logger.warning(f"pretrain_from set but {ckpt_path} not found, skipping")

    # D6/D7: optional teacher-aware VA distillation
    teacher_cfg = cfg.get("teacher", {})
    teacher_enabled = teacher_cfg.get("enabled", False)
    teacher_map = None
    teacher_audit = None
    teacher_variant = teacher_cfg.get("variant", "plain") if teacher_enabled else "plain"
    teacher_weighting_diag = {}
    if teacher_enabled:
        from src.methods.D6_teacher.teacher_artifacts import (
            load_teacher_map, join_teacher_to_samples, save_teacher_audit)
        t_source = teacher_cfg.get("artifact_paths") or teacher_cfg.get("artifact_path")
        if not t_source:
            raise ValueError(
                "teacher.enabled=true but teacher.artifact_path/artifact_paths is missing"
            )
        raw_map = load_teacher_map(t_source)
        source_desc = t_source if isinstance(t_source, str) else ", ".join(str(p) for p in t_source)
        logger.info(f"Loaded teacher artifact: {len(raw_map)} entries from {source_desc}")
        # Build sample keys and langs for join
        t_sample_keys = [
            make_sample_key(s["id"], s["aspect_index"], s.get("lang"))
            for s in train_data
        ]
        t_sample_langs = [s.get("lang", "") for s in train_data]
        teacher_map, teacher_audit = join_teacher_to_samples(
            sample_keys=t_sample_keys,
            teacher_map=raw_map,
            lang_weights=teacher_cfg.get("lang_weights"),
            use_confidence=teacher_cfg.get("use_confidence", False),
            confidence_clip_min=teacher_cfg.get("confidence_clip_min", 0.0),
            confidence_clip_max=teacher_cfg.get("confidence_clip_max", 1.0),
            confidence_threshold=teacher_cfg.get("confidence_threshold", 0.0),
            sample_langs=t_sample_langs,
        )
        logger.info(f"Teacher join: matched={teacher_audit['num_teacher_matched']}/"
                     f"{teacher_audit['num_samples_total']} "
                     f"(ratio={teacher_audit['teacher_match_ratio']}) "
                     f"langs={teacher_audit['langs_present']}")
        # D7: explanation coverage log
        expl_cov = teacher_audit.get("explanation_coverage_ratio", 0)
        if expl_cov > 0:
            logger.info(f"Teacher variant={teacher_variant}, "
                        f"explanation_coverage={expl_cov}")

        teacher_audit["teacher_sources"] = (
            [t_source] if isinstance(t_source, str) else [str(p) for p in t_source]
        )
        teacher_audit["num_teacher_sources"] = len(teacher_audit["teacher_sources"])

        # D7: teacher weighting (disagreement / expl_quality / confidence)
        weighting_cfg = teacher_cfg.get("weighting", {})
        if weighting_cfg.get("enabled", False):
            from src.methods.D7_expl_teacher.teacher_weighting import compute_teacher_weights
            # Align raw teacher records to runtime key space (new key with legacy fallback).
            raw_map_aligned = {}
            gold_va_map = {}
            for s in train_data:
                key = make_sample_key(s["id"], s["aspect_index"], s.get("lang"))
                legacy_key = legacy_sample_key(s["id"], s["aspect_index"])
                rec = raw_map.get(key)
                if rec is None and legacy_key != key:
                    rec = raw_map.get(legacy_key)
                if rec is not None:
                    raw_map_aligned[key] = rec
                if s.get("v") is not None and s.get("a") is not None:
                    gold_va_map[key] = (s["v"], s["a"])
            tw_weights, teacher_weighting_diag = compute_teacher_weights(
                t_sample_keys, raw_map_aligned, gold_va_map, weighting_cfg)
            # Apply D7 weights into teacher_map (multiply with existing weight)
            for key in t_sample_keys:
                if key in teacher_map and teacher_map[key]["teacher_mask"]:
                    teacher_map[key]["teacher_weight"] *= tw_weights.get(key, 1.0)
            logger.info(f"D7 weighting: mean={teacher_weighting_diag.get('mean_teacher_weight', 1.0):.4f}")

        save_teacher_audit(teacher_audit, run_dir / "teacher_audit.json")

    # Recipe: partial freeze (before optimizer setup)
    freeze_until = cfg.get("freeze_until", 0)
    if freeze_until > 0:
        from src.train.recipe import freeze_encoder_layers
        freeze_encoder_layers(encoder, freeze_until=freeze_until)

    # Optimizer: LLRD or flat LR
    lr = cfg.get("lr", 2e-5)
    weight_decay = cfg.get("weight_decay", 0.0)
    llrd_factor = cfg.get("llrd", 0.0)  # 0 = off
    head_modules = [va_head]
    if fusion_module is not None:
        head_modules.append(fusion_module)
    if adv_enabled and lang_discriminator is not None:
        head_modules.append(lang_discriminator)
    if arousal_amp_enabled and ordinal_head is not None:
        head_modules.append(ordinal_head)
    if polarity_enabled and polarity_head is not None:
        head_modules.append(polarity_head)

    if llrd_factor > 0:
        from src.train.recipe import build_llrd_param_groups
        param_groups = build_llrd_param_groups(
            encoder, head_modules, lr=lr, weight_decay=weight_decay,
            llrd_factor=llrd_factor)
        optimizer = torch.optim.AdamW(param_groups, lr=lr)
    else:
        params = [p for p in encoder.parameters() if p.requires_grad]
        for m in head_modules:
            params += list(m.parameters())
        if weight_decay > 0:
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.Adam(params, lr=lr)

    # Recipe: EMA
    ema = None
    ema_decay = cfg.get("ema", 0.0)  # 0 = off
    if ema_decay > 0:
        from src.train.recipe import EMA
        ema_modules = [encoder, va_head]
        if fusion_module is not None:
            ema_modules.append(fusion_module)
        ema = EMA(ema_modules, decay=ema_decay)

    # Gradient accumulation
    grad_accum_steps = cfg.get("grad_accum", 1)

    input_fmt = cfg.get("input_format", "aspect_sep_text")
    max_len = cfg.get("max_len", 128)
    bs = cfg.get("batch_size", 16)
    loss_mode = cfg.get("loss", "mse")
    w_v = cfg.get("va_weight_v", 1.0)
    w_a = cfg.get("va_weight_a", 1.0)
    # Optional: consume teacher explanation text as extra input context.
    teacher_expl_as_input = teacher_cfg.get("explanation_as_input", False) if teacher_enabled else False
    teacher_expl_prefix = teacher_cfg.get("explanation_prefix", "teacher_explanation")
    teacher_expl_min_q = teacher_cfg.get("explanation_min_quality", 0.0)
    if teacher_expl_as_input:
        logger.info("Teacher explanation-as-input enabled: "
                    f"prefix='{teacher_expl_prefix}', min_quality={teacher_expl_min_q}")

    # VA-region loss reweighting
    region_cfg = cfg.get("va_region_weight", {})
    region_weight_enabled = region_cfg.get("enabled", False)
    region_weight_map = None
    region_weight_mse = True  # Whether to apply region weights to MSE loss
    if region_weight_enabled:
        from src.models.va_region_weights import compute_va_region_weights, DEFAULT_REGION_WEIGHTS
        region_weight_map = region_cfg.get("weights", None)
        if region_weight_map is None:
            region_weight_map = DEFAULT_REGION_WEIGHTS
        apply_to = region_cfg.get("apply_to", "all")  # "all" or "ordinal_rank_only"
        region_weight_mse = (apply_to != "ordinal_rank_only")
        logger.info(f"VA-region reweighting enabled: {region_weight_map} (apply_to={apply_to})")

    # VA target normalization (z-score)
    va_norm_enabled = cfg.get("va_target_norm", False)
    va_norm_stats = None
    if va_norm_enabled:
        _vs = [s["v"] for s in train_data if s.get("v") is not None]
        _as = [s["a"] for s in train_data if s.get("a") is not None]
        va_norm_stats = {
            "v_mean": np.mean(_vs), "v_std": max(np.std(_vs), 1e-6),
            "a_mean": np.mean(_as), "a_std": max(np.std(_as), 1e-6),
        }
        logger.info(f"VA target norm: v={va_norm_stats['v_mean']:.3f}±{va_norm_stats['v_std']:.3f}, "
                     f"a={va_norm_stats['a_mean']:.3f}±{va_norm_stats['a_std']:.3f}")

    train_loader = build_dimasr_dataloader(
        train_data, tokenizer, batch_size=bs, shuffle=True,
        max_len=max_len, input_format=input_fmt,
        teacher_map=teacher_map,
        llm_sidecar=llm_train_sidecar,
        teacher_explanation_as_input=teacher_expl_as_input,
        teacher_explanation_prefix=teacher_expl_prefix,
        teacher_explanation_min_quality=teacher_expl_min_q)

    # Scheduler: linear warmup + cosine annealing (when configured)
    scheduler_type = cfg.get("scheduler", None)
    grad_clip = cfg.get("grad_clip", 0.0)
    scheduler = None
    if scheduler_type == "cosine":
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
        n_epochs_cfg = cfg.get("n_epochs", 5)
        total_steps = n_epochs_cfg * len(train_loader)
        warmup_ratio = cfg.get("warmup_ratio", 0.0)
        warmup_steps = int(total_steps * warmup_ratio)
        if warmup_steps > 0:
            warmup_sched = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
            cosine_sched = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
            scheduler = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_steps])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # Train
    n_epochs = cfg.get("n_epochs", 5)
    sigma_weight_mode = cfg.get("sigma_weight_mode", None)
    sigma_warmup = cfg.get("sigma_warmup_epochs", 1)
    # D6/D7 teacher 配置
    teacher_loss_weight = teacher_cfg.get("loss_weight", 0.3) if teacher_enabled else 0.0
    teacher_loss_mode = resolve_teacher_loss_mode(teacher_cfg) if teacher_enabled else "mse"
    teacher_warmup = teacher_cfg.get("warmup_epochs", 0) if teacher_enabled else 999
    teacher_ramp = teacher_cfg.get("ramp_epochs", 0) if teacher_enabled else 0
    if teacher_enabled and teacher_loss_weight > 0 and teacher_warmup >= n_epochs:
        logger.warning(
            "Teacher warmup_epochs (%s) >= n_epochs (%s); teacher loss may never activate in this run",
            teacher_warmup,
            n_epochs,
        )
    # D7: channel weights for V/A
    t_cw_cfg = teacher_cfg.get("channel_weights", {}) if teacher_enabled else {}
    teacher_channel_weights = None
    if t_cw_cfg and (t_cw_cfg.get("v", 1.0) != 1.0 or t_cw_cfg.get("a", 1.0) != 1.0):
        teacher_channel_weights = (t_cw_cfg.get("v", 1.0), t_cw_cfg.get("a", 1.0))
    # D9: synthetic loss config
    synth_loss_weight = synth_cfg.get("loss_weight", 0.3) if synth_enabled else 0.0
    synth_use_uncertainty = synth_cfg.get("uncertainty_weighting", True) if synth_enabled else False
    if synth_enabled:
        logger.info(f"D9: synthetic loss_weight={synth_loss_weight}, "
                     f"uncertainty_weighting={synth_use_uncertainty}")
    # D11: auxiliary data loss config
    aux_loss_weight = aux_cfg.get("loss_weight", 0.3) if aux_cfg.get("enabled", False) else 0.0
    if aux_cfg.get("enabled", False):
        logger.info(f"D11: auxiliary loss_weight={aux_loss_weight}")
    aux_batch_weight = aux_loss_weight if aux_cfg.get("enabled", False) else 1.0

    # D19: Calibration-aware training config
    calib_aware_cfg = cfg.get("calibration_aware", {})
    calib_aware_enabled = calib_aware_cfg.get("enabled", False)
    calib_aware_weight = calib_aware_cfg.get("weight", 0.1) if calib_aware_enabled else 0.0
    calib_aware_mode = calib_aware_cfg.get("mode", "variance") if calib_aware_enabled else "variance"
    calib_aware_warmup = calib_aware_cfg.get("warmup_epochs", 1) if calib_aware_enabled else 999
    calib_aware_dw_v = calib_aware_cfg.get("dim_weight_v", 1.0) if calib_aware_enabled else 1.0
    calib_aware_dw_a = calib_aware_cfg.get("dim_weight_a", 2.0) if calib_aware_enabled else 1.0
    if calib_aware_enabled:
        logger.info(f"D19: calibration-aware training enabled, mode={calib_aware_mode}, "
                    f"weight={calib_aware_weight}, warmup={calib_aware_warmup}, "
                    f"dim_weight_v={calib_aware_dw_v}, dim_weight_a={calib_aware_dw_a}")

    # D23: R-Drop (Dropout Consistency Regularization)
    rdrop_cfg = cfg.get("rdrop", {})
    rdrop_enabled = rdrop_cfg.get("enabled", False)
    rdrop_weight = rdrop_cfg.get("weight", 0.1) if rdrop_enabled else 0.0
    rdrop_mode = rdrop_cfg.get("mode", "mse") if rdrop_enabled else "mse"
    rdrop_warmup = rdrop_cfg.get("warmup_epochs", 0) if rdrop_enabled else 999
    if rdrop_enabled:
        logger.info(f"D23: R-Drop enabled, weight={rdrop_weight}, mode={rdrop_mode}, "
                    f"warmup={rdrop_warmup}")

    # D24: Mixup (Feature Space Data Augmentation)
    mixup_cfg = cfg.get("mixup", {})
    mixup_enabled = mixup_cfg.get("enabled", False)
    mixup_alpha = mixup_cfg.get("alpha", 0.2) if mixup_enabled else 0.0
    mixup_prob = mixup_cfg.get("prob", 0.5) if mixup_enabled else 0.0
    if mixup_enabled:
        logger.info(f"D24: Mixup enabled, alpha={mixup_alpha}, prob={mixup_prob}")

    # D28: Contrastive Regression + Distribution Matching
    d28_contrast_cfg = cfg.get("d28_contrastive", {})
    d28_contrast_enabled = d28_contrast_cfg.get("enabled", False)
    d28_contrast_weight = d28_contrast_cfg.get("weight", 0.1) if d28_contrast_enabled else 0.0
    d28_contrast_temperature = d28_contrast_cfg.get("temperature", 0.07) if d28_contrast_enabled else 0.07
    d28_contrast_threshold = d28_contrast_cfg.get("threshold", 1.0) if d28_contrast_enabled else 1.0
    d28_contrast_focus_dim = d28_contrast_cfg.get("focus_dim", 1) if d28_contrast_enabled else 1
    d28_contrast_warmup = d28_contrast_cfg.get("warmup_epochs", 0) if d28_contrast_enabled else 999
    d28_contrast_same_lang = d28_contrast_cfg.get("same_lang_only", False) if d28_contrast_enabled else False

    d28_distmatch_cfg = cfg.get("d28_distmatch", {})
    d28_distmatch_enabled = d28_distmatch_cfg.get("enabled", False)
    d28_distmatch_weight = d28_distmatch_cfg.get("weight", 0.05) if d28_distmatch_enabled else 0.0
    d28_distmatch_mode = d28_distmatch_cfg.get("mode", "wasserstein") if d28_distmatch_enabled else "wasserstein"
    d28_distmatch_focus_dim = d28_distmatch_cfg.get("focus_dim", 1) if d28_distmatch_enabled else 1
    d28_distmatch_warmup = d28_distmatch_cfg.get("warmup_epochs", 0) if d28_distmatch_enabled else 999

    if d28_contrast_enabled or d28_distmatch_enabled:
        logger.info(f"D28: Contrastive Regression + Distribution Matching enabled")
        if d28_contrast_enabled:
            logger.info(f"  Contrastive: weight={d28_contrast_weight}, temp={d28_contrast_temperature}, "
                        f"threshold={d28_contrast_threshold}, focus_dim={d28_contrast_focus_dim}, warmup={d28_contrast_warmup}")
        if d28_distmatch_enabled:
            logger.info(f"  DistMatch: weight={d28_distmatch_weight}, mode={d28_distmatch_mode}, "
                        f"focus_dim={d28_distmatch_focus_dim}, warmup={d28_distmatch_warmup}")

    # D37: Variance improvement methods
    d37_var_reg_cfg = cfg.get("variance_regularization", {})
    d37_var_reg_enabled = d37_var_reg_cfg.get("enabled", False)
    d37_var_reg_weight = d37_var_reg_cfg.get("weight", 0.1) if d37_var_reg_enabled else 0.0
    d37_var_reg_mode = d37_var_reg_cfg.get("mode", "std") if d37_var_reg_enabled else "std"
    d37_var_reg_focus_dim = d37_var_reg_cfg.get("focus_dim", 1) if d37_var_reg_enabled else 1

    d37_quantile_cfg = cfg.get("quantile_regression", {})
    d37_quantile_enabled = d37_quantile_cfg.get("enabled", False)
    d37_quantile_weight = d37_quantile_cfg.get("weight", 0.2) if d37_quantile_enabled else 0.0
    d37_quantiles = d37_quantile_cfg.get("quantiles", [0.1, 0.5, 0.9]) if d37_quantile_enabled else [0.1, 0.5, 0.9]
    d37_quantile_focus_dim = d37_quantile_cfg.get("focus_dim", 1) if d37_quantile_enabled else 1

    if d37_var_reg_enabled or d37_quantile_enabled:
        logger.info(f"D37: Variance improvement methods enabled")
        if d37_var_reg_enabled:
            logger.info(f"  VarReg: weight={d37_var_reg_weight}, mode={d37_var_reg_mode}, focus_dim={d37_var_reg_focus_dim}")
        if d37_quantile_enabled:
            logger.info(f"  Quantile: weight={d37_quantile_weight}, quantiles={d37_quantiles}, focus_dim={d37_quantile_focus_dim}")

    # D10: Supervised contrastive learning (VA region as pseudo-labels)
    scl_cfg = cfg.get("contrastive", {})
    scl_enabled = scl_cfg.get("enabled", False)
    scl_loss_weight = scl_cfg.get("loss_weight", 0.1) if scl_enabled else 0.0
    scl_temperature = scl_cfg.get("temperature", 0.07) if scl_enabled else 0.07
    scl_warmup = scl_cfg.get("warmup_epochs", 0) if scl_enabled else 999
    if scl_enabled:
        from src.models.va_region_weights import _classify_region
        # Build region→int label mapping
        _scl_region_names = sorted({
            f"V_{vr}_A_{ar}" for vr in ("low", "mid", "high") for ar in ("low", "mid", "high")
        })
        _scl_region2id = {r: i for i, r in enumerate(_scl_region_names)}
        logger.info(f"D10: contrastive loss_weight={scl_loss_weight}, "
                     f"temperature={scl_temperature}, warmup={scl_warmup}")

    # D16: Adversarial training config
    adv_loss_weight = adv_cfg.get("loss_weight", 0.1) if adv_enabled else 0.0
    adv_lambda_max = adv_cfg.get("lambda_max", 1.0) if adv_enabled else 1.0
    adv_lambda_schedule = adv_cfg.get("lambda_schedule", "fixed") if adv_enabled else "fixed"
    adv_warmup = adv_cfg.get("warmup_epochs", 1) if adv_enabled else 999

    # Initialize variables for n_epochs=0 case
    total_loss = 0.0
    total_main_va_loss = 0.0
    total_teacher_loss = 0.0
    total_synth_loss = 0.0
    total_scl_loss = 0.0
    total_adv_loss = 0.0
    n_batches = 0

    for epoch in range(n_epochs):
        encoder.train(); va_head.train()
        if arousal_amp_enabled and ordinal_head is not None:
            ordinal_head.train()
        if polarity_enabled and polarity_head is not None:
            polarity_head.train()
        if adv_enabled and lang_discriminator is not None:
            lang_discriminator.train()
        optimizer.zero_grad()

        # D16: Compute dynamic lambda for this epoch
        if adv_enabled and adv_lambda_schedule == "progressive":
            # Progressive schedule: 0 → lambda_max over training
            # p = (epoch - warmup) / (n_epochs - warmup), clamped to [0, 1]
            if epoch < adv_warmup:
                adv_lambda_grl = 0.0
            else:
                p = (epoch - adv_warmup) / max(n_epochs - adv_warmup, 1)
                # DANN-style schedule: 2/(1+exp(-10*p)) - 1, scaled to [0, lambda_max]
                adv_lambda_grl = adv_lambda_max * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)
        elif adv_enabled:
            # Fixed lambda
            adv_lambda_grl = adv_lambda_max if epoch >= adv_warmup else 0.0
        else:
            adv_lambda_grl = 0.0
        total_loss = 0.0
        total_main_va_loss = 0.0
        total_teacher_loss = 0.0
        total_synth_loss = 0.0
        total_scl_loss = 0.0
        total_adv_loss = 0.0
        total_ordinal_loss = 0.0
        total_rank_loss = 0.0
        total_calib_loss = 0.0
        total_diversity_loss = 0.0
        total_rdrop_loss = 0.0
        total_contrast_loss = 0.0
        total_distmatch_loss = 0.0
        total_var_reg_loss = 0.0
        total_quantile_loss = 0.0
        total_polarity_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            h = encoder(ids, mask)
            h = apply_feature_fusion(h, batch, fusion_module, device)

            if "va" not in batch:
                continue
            target = batch["va"].to(device)
            target_raw = target  # keep raw for region weight classification
            if va_norm_enabled and va_norm_stats is not None:
                target = target.clone()
                target[:, 0] = (target[:, 0] - va_norm_stats["v_mean"]) / va_norm_stats["v_std"]
                target[:, 1] = (target[:, 1] - va_norm_stats["a_mean"]) / va_norm_stats["a_std"]

            # D24: Mixup in feature space
            if mixup_enabled and np.random.rand() < mixup_prob:
                lam = sample_mixup_lambda(mixup_alpha, device)
                h, target = mixup_data(h, target, lam)
                # Update target_raw for mixup (used in ordinal/rank losses)
                if va_norm_enabled and va_norm_stats is not None:
                    # Denormalize target back to raw scale for target_raw
                    target_raw = target.clone()
                    target_raw[:, 0] = target_raw[:, 0] * va_norm_stats["v_std"] + va_norm_stats["v_mean"]
                    target_raw[:, 1] = target_raw[:, 1] * va_norm_stats["a_std"] + va_norm_stats["a_mean"]
                else:
                    target_raw = target

            if use_uncertainty:
                mu, log_sigma = va_head(h)
                sw = None
                if sigma_weight_mode and epoch >= sigma_warmup:
                    sw = sigma_weights(log_sigma, mode=sigma_weight_mode)
                loss = gaussian_nll_va(
                    mu,
                    log_sigma,
                    target,
                    sample_weights=sw,
                    is_auxiliary=batch["is_auxiliary"].to(device) if "is_auxiliary" in batch else None,
                    auxiliary_loss_weight=aux_batch_weight,
                )
            else:
                pred = va_head(h)
                rw = None
                if region_weight_enabled and region_weight_mse:
                    rw = compute_va_region_weights(target_raw, region_weight_map, normalize=True)
                loss = va_loss(
                    pred,
                    target,
                    mode=loss_mode,
                    weight_v=w_v,
                    weight_a=w_a,
                    sample_weights=rw,
                    is_auxiliary=batch["is_auxiliary"].to(device) if "is_auxiliary" in batch else None,
                    auxiliary_loss_weight=aux_batch_weight,
                )
            l_main_va = loss.item()

            # D6/D7: teacher VA distillation loss (with warmup + ramp schedule)
            l_teacher = torch.tensor(0.0, device=device)
            teacher_w_eff = teacher_weight_schedule(
                epoch, teacher_loss_weight, teacher_warmup, teacher_ramp
            ) if teacher_enabled else 0.0
            if teacher_w_eff > 0 and "teacher_mask" in batch:
                t_mask = batch["teacher_mask"].to(device)    # (B,)
                if t_mask.sum() > 0:
                    t_va = batch["teacher_va"].to(device)    # (B, 2)
                    t_w = batch["teacher_weight"].to(device)  # (B,)
                    student_va = pred if not use_uncertainty else mu
                    l_teacher = teacher_va_distill_loss(
                        student_va, t_va, mask=t_mask, weight=t_w,
                        mode=teacher_loss_mode,
                        channel_weights=teacher_channel_weights)
                    loss = loss + teacher_w_eff * l_teacher

            # D9: Synthetic uncertainty-weighted loss (separate from main VA loss)
            l_synth = torch.tensor(0.0, device=device)
            if synth_enabled and synth_loss_weight > 0 and "is_synthetic" in batch:
                synth_mask = batch["is_synthetic"].to(device)  # (B,)
                n_synth = synth_mask.sum().item()
                if n_synth > 0:
                    synth_idx = synth_mask.bool()
                    student_va_synth = (pred if not use_uncertainty else mu)[synth_idx]
                    target_synth = target[synth_idx]
                    unc_synth = batch["synth_uncertainty"].to(device)[synth_idx]
                    if synth_use_uncertainty:
                        l_synth = synthetic_uncertainty_loss(
                            student_va_synth, target_synth, unc_synth,
                            mode=loss_mode, weight_v=w_v, weight_a=w_a)
                    else:
                        l_synth = va_loss(
                            student_va_synth, target_synth,
                            mode=loss_mode, weight_v=w_v, weight_a=w_a)
                    loss = loss + synth_loss_weight * l_synth

            # D10: Supervised contrastive loss (VA region pseudo-labels)
            l_scl = torch.tensor(0.0, device=device)
            if scl_enabled and epoch >= scl_warmup:
                # Build region labels from gold VA
                t_cpu = target_raw.detach().cpu()
                region_ids = torch.tensor([
                    _scl_region2id[_classify_region(t_cpu[i, 0].item(), t_cpu[i, 1].item())]
                    for i in range(t_cpu.shape[0])
                ], device=device)
                # Only compute if at least 2 distinct labels in batch
                n_unique = region_ids.unique().numel()
                if n_unique >= 2:
                    l_scl = sup_con_loss(h, region_ids, temperature=scl_temperature)
                    loss = loss + scl_loss_weight * l_scl

            # D16: Adversarial language-invariant representation learning
            l_adv = torch.tensor(0.0, device=device)
            if adv_enabled and epoch >= adv_warmup and lang_discriminator is not None:
                from src.methods.D16_adversarial.adversarial_lang import gradient_reversal
                # Get language labels from batch
                lang_strs = batch["lang"]  # list of strings
                lang_ids = torch.tensor([lang2id.get(l, 0) for l in lang_strs], device=device)
                # Apply gradient reversal to encoder output
                h_reversed = gradient_reversal(h, adv_lambda_grl)
                # Predict language from reversed features
                lang_logits = lang_discriminator(h_reversed)
                # Cross-entropy loss (discriminator tries to predict language, encoder tries to fool it)
                l_adv = torch.nn.functional.cross_entropy(lang_logits, lang_ids)
                loss = loss + adv_loss_weight * l_adv

            # D18: Arousal signal amplification (ordinal + ranking)
            l_ordinal = torch.tensor(0.0, device=device)
            l_rank = torch.tensor(0.0, device=device)
            if arousal_amp_enabled and ordinal_head is not None:
                ordinal_w = arousal_amp_cfg.get("ordinal_weight", 0.3)
                rank_w = arousal_amp_cfg.get("rank_weight", 0.1)
                target_a_raw = target_raw[:, 1]  # use raw (unnormalized) arousal

                # Ordinal classification loss
                if ordinal_w > 0:
                    ordinal_logits = ordinal_head(h)
                    l_ordinal = ordinal_arousal_loss(
                        ordinal_logits, target_a_raw, ordinal_boundaries)
                    loss = loss + ordinal_w * l_ordinal

                # Pairwise ranking loss
                if rank_w > 0:
                    student_va = pred if not use_uncertainty else mu
                    l_rank = arousal_rank_loss(
                        student_va, target_raw,
                        margin=arousal_amp_cfg.get("rank_margin", 0.0))
                    loss = loss + rank_w * l_rank

            # D39: Polarity classification auxiliary loss
            l_polarity = torch.tensor(0.0, device=device)
            if polarity_enabled and polarity_head is not None:
                polarity_w = polarity_cfg.get("weight", 0.1)
                polarity_logits = polarity_head(h)
                l_polarity = polarity_classification_loss(
                    polarity_logits, target_raw[:, 0], polarity_boundaries)
                loss = loss + polarity_w * l_polarity

            # D37: Variance improvement methods
            l_var_reg = torch.tensor(0.0, device=device)
            l_quantile = torch.tensor(0.0, device=device)
            if d37_var_reg_enabled:
                student_va = pred if not use_uncertainty else mu
                l_var_reg = variance_regularization_loss(
                    student_va, target_raw,
                    focus_dim=d37_var_reg_focus_dim,
                    mode=d37_var_reg_mode
                )
                loss = loss + d37_var_reg_weight * l_var_reg
            if d37_quantile_enabled:
                student_va = pred if not use_uncertainty else mu
                l_quantile = multi_quantile_loss(
                    student_va, target_raw,
                    quantiles=d37_quantiles,
                    focus_dim=d37_quantile_focus_dim
                )
                loss = loss + d37_quantile_weight * l_quantile

            # D19: Calibration-aware training loss
            l_calib = torch.tensor(0.0, device=device)
            if calib_aware_enabled and epoch >= calib_aware_warmup:
                student_va = pred if not use_uncertainty else mu
                if calib_aware_mode == "slope":
                    l_calib = slope_alignment_loss(
                        student_va, target_raw,
                        dim_weight_v=calib_aware_dw_v, dim_weight_a=calib_aware_dw_a)
                else:
                    l_calib = variance_preservation_loss(
                        student_va, target_raw,
                        dim_weight_v=calib_aware_dw_v, dim_weight_a=calib_aware_dw_a)
                loss = loss + calib_aware_weight * l_calib

            # D21: Adapter diversity loss (penalize V/A adapters being too similar)
            l_diversity = torch.tensor(0.0, device=device)
            if decoupled_enabled and decoupled_cfg.get("diversity_weight", 0.0) > 0:
                h_v, h_a = va_head.get_adapter_features(h)
                # Cosine similarity → penalize high similarity
                cos_sim = torch.nn.functional.cosine_similarity(h_v, h_a, dim=-1).mean()
                l_diversity = cos_sim.abs()
                loss = loss + decoupled_cfg["diversity_weight"] * l_diversity

            # D23: R-Drop consistency loss (dropout regularization)
            l_rdrop = torch.tensor(0.0, device=device)
            if rdrop_enabled and epoch >= rdrop_warmup:
                # Forward pass with different dropout mask
                h2 = encoder(ids, mask)
                if use_uncertainty:
                    mu2, _ = va_head(h2)
                    pred2 = mu2
                else:
                    pred2 = va_head(h2)
                # Consistency loss between two predictions
                student_va = pred if not use_uncertainty else mu
                l_rdrop = rdrop_loss(student_va, pred2, mode=rdrop_mode)
                loss = loss + rdrop_weight * l_rdrop

            # D28: Contrastive Regression + Distribution Matching
            l_contrast = torch.tensor(0.0, device=device)
            l_distmatch = torch.tensor(0.0, device=device)

            if d28_contrast_enabled and epoch >= d28_contrast_warmup:
                # Contrastive regression loss on features
                import torch.nn.functional as F
                h_normalized = F.normalize(h, dim=-1)
                # Language-aware mask: only compute contrastive loss within same language
                lang_mask = None
                if d28_contrast_same_lang and "lang" in batch:
                    lang_strs = batch["lang"]
                    B = len(lang_strs)
                    lang_mask = torch.zeros(B, B, dtype=torch.bool, device=device)
                    for i in range(B):
                        for j in range(B):
                            lang_mask[i, j] = (lang_strs[i] == lang_strs[j])
                l_contrast = contrastive_regression_loss(
                    h_normalized,
                    target_raw,
                    temperature=d28_contrast_temperature,
                    threshold=d28_contrast_threshold,
                    focus_dim=d28_contrast_focus_dim,
                    pair_mask=lang_mask
                )
                loss = loss + d28_contrast_weight * l_contrast

            if d28_distmatch_enabled and epoch >= d28_distmatch_warmup:
                # Distribution matching loss on predictions
                student_va = pred if not use_uncertainty else mu
                l_distmatch = distribution_matching_loss(
                    student_va,
                    target_raw,
                    mode=d28_distmatch_mode,
                    focus_dim=d28_distmatch_focus_dim
                )
                loss = loss + d28_distmatch_weight * l_distmatch

            # Gradient accumulation: scale loss and accumulate
            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            n_batches += 1

            if n_batches % grad_accum_steps == 0 or n_batches == len(train_loader):
                if grad_clip > 0:
                    all_params = [p for p in encoder.parameters() if p.requires_grad]
                    for m in head_modules:
                        all_params += [p for p in m.parameters() if p.requires_grad]
                    torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if ema is not None:
                    ema.update()
                optimizer.zero_grad()

            total_loss += loss.item()
            total_main_va_loss += l_main_va
            total_teacher_loss += l_teacher.item()
            total_synth_loss += l_synth.item()
            total_scl_loss += l_scl.item()
            total_adv_loss += l_adv.item()
            if arousal_amp_enabled:
                total_ordinal_loss = total_ordinal_loss + l_ordinal.item()
                total_rank_loss = total_rank_loss + l_rank.item()
            if calib_aware_enabled:
                total_calib_loss += l_calib.item()
            if decoupled_enabled:
                total_diversity_loss += l_diversity.item()
            if rdrop_enabled:
                total_rdrop_loss += l_rdrop.item()
            if d28_contrast_enabled:
                total_contrast_loss += l_contrast.item()
            if d28_distmatch_enabled:
                total_distmatch_loss += l_distmatch.item()
            if d37_var_reg_enabled:
                total_var_reg_loss += l_var_reg.item()
            if d37_quantile_enabled:
                total_quantile_loss += l_quantile.item()
            if polarity_enabled:
                total_polarity_loss += l_polarity.item()

        avg = total_loss / max(n_batches, 1)
        avg_main = total_main_va_loss / max(n_batches, 1)
        log_msg = f"Epoch {epoch+1}/{n_epochs} loss={avg:.4f} va={avg_main:.4f}"
        if synth_enabled:
            avg_s = total_synth_loss / max(n_batches, 1)
            log_msg += (f" synth={avg_s:.4f}(w={synth_loss_weight:.3f},"
                        f"contrib={synth_loss_weight*avg_s:.4f})")
        if teacher_enabled:
            avg_t = total_teacher_loss / max(n_batches, 1)
            log_msg += (f" teacher={avg_t:.4f}(w_eff={teacher_w_eff:.4f},"
                        f"contrib={teacher_w_eff*avg_t:.4f})")
        if scl_enabled:
            avg_scl = total_scl_loss / max(n_batches, 1)
            log_msg += (f" scl={avg_scl:.4f}(w={scl_loss_weight:.3f},"
                        f"contrib={scl_loss_weight*avg_scl:.4f})")
        if adv_enabled:
            avg_adv = total_adv_loss / max(n_batches, 1)
            log_msg += (f" adv={avg_adv:.4f}(w={adv_loss_weight:.3f},"
                        f"λ={adv_lambda_grl:.3f},contrib={adv_loss_weight*avg_adv:.4f})")
        if arousal_amp_enabled:
            avg_ord = total_ordinal_loss / max(n_batches, 1)
            avg_rnk = total_rank_loss / max(n_batches, 1)
            ord_w = arousal_amp_cfg.get("ordinal_weight", 0.3)
            rnk_w = arousal_amp_cfg.get("rank_weight", 0.1)
            log_msg += (f" ordinal={avg_ord:.4f}(w={ord_w:.2f})"
                        f" rank={avg_rnk:.4f}(w={rnk_w:.2f})")
        if calib_aware_enabled:
            avg_cal = total_calib_loss / max(n_batches, 1)
            log_msg += (f" calib={avg_cal:.4f}(w={calib_aware_weight:.3f},"
                        f"contrib={calib_aware_weight*avg_cal:.4f})")
        if decoupled_enabled and decoupled_cfg.get("diversity_weight", 0.0) > 0:
            avg_div = total_diversity_loss / max(n_batches, 1)
            dw = decoupled_cfg["diversity_weight"]
            log_msg += (f" div={avg_div:.4f}(w={dw:.3f},"
                        f"contrib={dw*avg_div:.4f})")
        if rdrop_enabled:
            avg_rdrop = total_rdrop_loss / max(n_batches, 1)
            log_msg += (f" rdrop={avg_rdrop:.4f}(w={rdrop_weight:.3f},"
                        f"contrib={rdrop_weight*avg_rdrop:.4f})")
        if d28_contrast_enabled:
            avg_contrast = total_contrast_loss / max(n_batches, 1)
            log_msg += (f" contrast={avg_contrast:.4f}(w={d28_contrast_weight:.3f},"
                        f"contrib={d28_contrast_weight*avg_contrast:.4f})")
        if d28_distmatch_enabled:
            avg_distmatch = total_distmatch_loss / max(n_batches, 1)
            log_msg += (f" distmatch={avg_distmatch:.4f}(w={d28_distmatch_weight:.3f},"
                        f"contrib={d28_distmatch_weight*avg_distmatch:.4f})")
        if d37_var_reg_enabled:
            avg_var_reg = total_var_reg_loss / max(n_batches, 1)
            log_msg += (f" var_reg={avg_var_reg:.4f}(w={d37_var_reg_weight:.3f})")
        if d37_quantile_enabled:
            avg_quantile = total_quantile_loss / max(n_batches, 1)
            log_msg += (f" quantile={avg_quantile:.4f}(w={d37_quantile_weight:.3f})")
        if polarity_enabled:
            avg_pol = total_polarity_loss / max(n_batches, 1)
            pol_w = polarity_cfg.get("weight", 0.1)
            log_msg += (f" polarity={avg_pol:.4f}(w={pol_w:.3f})")
        logger.info(log_msg)

    # Save checkpoint (use EMA weights if available)
    if ema is not None:
        ema.apply_shadow()
    ckpt_data = _build_checkpoint_data(
        encoder=encoder,
        va_head=va_head,
        fusion_module=fusion_module,
        ordinal_head=ordinal_head if arousal_amp_enabled else None,
    )
    torch.save(ckpt_data, run_dir / "checkpoint.pt")
    logger.info(f"Saved checkpoint to {run_dir / 'checkpoint.pt'}")

    # Diagnostics
    n_single = sum(1 for s in train_data if len(s["sample_aspects"]) == 1)
    n_multi = len(train_data) - n_single
    # Truncation rate: count samples where tokenized input hits max_len
    n_trunc = 0
    for s in train_data:
        inp = render_dimasr_input(s, input_fmt)
        toks = tokenizer(inp, truncation=False)["input_ids"]
        if len(toks) > max_len:
            n_trunc += 1
    trunc_rate = n_trunc / max(len(train_data), 1)
    logger.info(f"Diagnostics: n_single_aspect={n_single}, n_multi_aspect={n_multi}, truncation_rate={trunc_rate:.4f}")

    # Evaluate + predict
    metrics = {
        "run_dir": str(run_dir),
        "truncation_rate": round(trunc_rate, 4),
        "n_single_aspect": n_single,
        "n_multi_aspect": n_multi,
    }
    # Recipe diagnostics
    if llrd_factor > 0:
        metrics["llrd"] = llrd_factor
    if ema_decay > 0:
        metrics["ema"] = ema_decay
    if freeze_until > 0:
        metrics["freeze_until"] = freeze_until
    if grad_accum_steps > 1:
        metrics["grad_accum"] = grad_accum_steps
    if scheduler_type:
        metrics["scheduler"] = scheduler_type
    if grad_clip > 0:
        metrics["grad_clip"] = grad_clip

    # D20: layer aggregation diagnostics
    if hasattr(encoder, 'layer_aggregation') and encoder.layer_aggregation:
        mix_w = torch.softmax(encoder.scalar_mix.weights, dim=0).detach().cpu().tolist()
        gamma = encoder.scalar_mix.gamma.item()
        metrics["layer_mix_gamma"] = round(gamma, 4)
        # Log top-5 layers by weight
        top5 = sorted(enumerate(mix_w), key=lambda x: -x[1])[:5]
        metrics["layer_mix_top5"] = {f"L{i}": round(w, 4) for i, w in top5}
        logger.info(f"D20: ScalarMix gamma={gamma:.4f}, top5={metrics['layer_mix_top5']}")

    if llm_repr_state["enabled"]:
        metrics["llm_repr_enabled"] = True
        metrics["llm_repr_fusion"] = getattr(fusion_module, "fusion_type", llm_repr_cfg.get("fusion", "concat"))
        metrics["llm_repr_proj_dim"] = getattr(fusion_module, "proj_dim", 0)
        metrics["llm_repr_train_hit_rate"] = llm_repr_state["coverage"]["train"]["hit_rate"]
        metrics["llm_repr_dev_hit_rate"] = llm_repr_state["coverage"]["dev"]["hit_rate"]
        metrics["llm_repr_test_hit_rate"] = llm_repr_state["coverage"]["test"]["hit_rate"]

    # D6/D7 teacher 诊断指标
    if teacher_enabled:
        metrics["teacher_enabled"] = True
        metrics["teacher_variant"] = teacher_variant
        metrics["teacher_explanation_as_input"] = bool(teacher_expl_as_input)
        if teacher_expl_as_input:
            metrics["teacher_explanation_min_quality"] = float(teacher_expl_min_q)
        metrics["teacher_loss_weight"] = teacher_loss_weight
        metrics["teacher_loss_mode"] = teacher_loss_mode
        metrics["teacher_warmup_epochs"] = teacher_warmup
        metrics["teacher_ramp_epochs"] = teacher_ramp
        metrics["teacher_w_eff_final"] = round(teacher_weight_schedule(
            n_epochs - 1, teacher_loss_weight, teacher_warmup, teacher_ramp), 4)
        metrics["teacher_loss_train"] = round(total_teacher_loss / max(n_batches, 1), 4)
        if teacher_channel_weights:
            metrics["teacher_channel_weight_v"] = teacher_channel_weights[0]
            metrics["teacher_channel_weight_a"] = teacher_channel_weights[1]
        if teacher_audit:
            metrics["teacher_match_ratio"] = teacher_audit["teacher_match_ratio"]
            metrics["teacher_num_matched"] = teacher_audit["num_teacher_matched"]
            metrics["teacher_num_missing"] = teacher_audit["num_teacher_missing"]
            metrics["teacher_langs"] = ",".join(teacher_audit["langs_present"])
            metrics["teacher_use_confidence"] = teacher_audit["use_confidence"]
            # D7 explanation audit
            metrics["teacher_artifact_variant"] = teacher_audit.get(
                "teacher_artifact_variant", "plain")
            expl_cov = teacher_audit.get("explanation_coverage_ratio", 0)
            if expl_cov > 0:
                metrics["teacher_explanation_coverage"] = expl_cov
                eq_mean = teacher_audit.get("expl_quality_mean")
                if eq_mean is not None:
                    metrics["teacher_expl_quality_mean"] = eq_mean
        # D7 weighting diagnostics
        if teacher_weighting_diag:
            for k, v in teacher_weighting_diag.items():
                metrics[f"teacher_w_{k}"] = v


    # Post-hoc calibration: fit on dev, apply to test
    va_calib_enabled = cfg.get("va_calibration", False)
    va_calib_v, va_calib_a = None, None  # calibrator objects

    for split_name, data, samples_key in [
        ("dev", dev_data, "dev_samples"),
        ("test", test_data, "test_samples"),
    ]:
        if not data:
            continue
        llm_sidecar = llm_dev_sidecar if split_name == "dev" else llm_test_sidecar
        preds = _predict(
            encoder,
            va_head,
            data,
            tokenizer,
            device,
            cfg,
            va_norm_stats=va_norm_stats,
            llm_sidecar=llm_sidecar,
            fusion_module=fusion_module,
        )

        # Apply calibration to test predictions (fitted from dev)
        if va_calib_enabled and va_calib_v is not None and split_name == "test":
            vp_raw = np.array([p["v_pred"] for p in preds])
            ap_raw = np.array([p["a_pred"] for p in preds])
            vp_cal = np.clip(va_calib_v.transform(vp_raw), 1.0, 9.0)
            ap_cal = np.clip(va_calib_a.transform(ap_raw), 1.0, 9.0)
            for i, p in enumerate(preds):
                p["v_pred"] = round(float(vp_cal[i]), 2)
                p["a_pred"] = round(float(ap_cal[i]), 2)

        # Write predictions
        prefix = f"{split_name}_" if split_name == "test" else ""
        write_predictions(preds, run_dir / f"predictions_{split_name}.jsonl")

        # Compute metrics if gold available
        has_gold = all(p.get("v_true") is not None for p in preds)
        if has_gold:
            vp = np.array([p["v_pred"] for p in preds])
            ap = np.array([p["a_pred"] for p in preds])
            vt = np.array([p["v_true"] for p in preds])
            at = np.array([p["a_true"] for p in preds])
            pfx = f"{split_name}_" if split_name != "dev" else ""
            metrics[f"{pfx}rmse_v"] = rmse_v(vp, vt)
            metrics[f"{pfx}rmse_a"] = rmse_a(ap, at)
            metrics[f"{pfx}rmse_va"] = rmse_va(vp, ap, vt, at)
            metrics[f"{pfx}pcc_v"] = pcc_v(vp, vt)
            metrics[f"{pfx}pcc_a"] = pcc_a(ap, at)

            # Fit calibration from dev
            if va_calib_enabled and split_name == "dev":
                from src.train.calibration import make_calibrator
                calib_cfg = cfg.get("va_calibration_method", {})
                method = calib_cfg.get("method", "ols") if isinstance(calib_cfg, dict) else "ols"
                calib_kwargs = {k: v for k, v in calib_cfg.items()
                                if k != "method"} if isinstance(calib_cfg, dict) else {}
                va_calib_v = make_calibrator(method, **calib_kwargs).fit(vp, vt)
                va_calib_a = make_calibrator(method, **calib_kwargs).fit(ap, at)
                v_p = va_calib_v.get_params()
                a_p = va_calib_a.get_params()
                logger.info(f"VA calibration [{method}]: "
                            f"V slope={v_p['slope']:.4f} int={v_p['intercept']:.4f}, "
                            f"A slope={a_p['slope']:.4f} int={a_p['intercept']:.4f}")

        # Uncertainty diagnostics
        if use_uncertainty and preds[0].get("sigma_v") is not None:
            sv = np.array([p["sigma_v"] for p in preds])
            sa = np.array([p["sigma_a"] for p in preds])
            pfx = f"{split_name}_" if split_name != "dev" else ""
            metrics[f"{pfx}mean_sigma_v"] = round(float(sv.mean()), 4)
            metrics[f"{pfx}mean_sigma_a"] = round(float(sa.mean()), 4)

    # Copy test predictions as main predictions.jsonl
    test_pred_path = run_dir / "predictions_test.jsonl"
    dev_pred_path = run_dir / "predictions_dev.jsonl"
    main_pred = run_dir / "predictions.jsonl"
    if test_pred_path.exists():
        import shutil
        shutil.copy(test_pred_path, main_pred)
    elif dev_pred_path.exists():
        import shutil
        shutil.copy(dev_pred_path, main_pred)

    save_metrics(metrics, run_dir)
    logger.info(f"Metrics: {metrics}")
    return metrics


def _predict(encoder, va_head, data, tokenizer, device, cfg, va_norm_stats=None,
             llm_sidecar=None, fusion_module=None):
    encoder.eval(); va_head.eval()
    if fusion_module is not None:
        fusion_module.eval()
    input_fmt = cfg.get("input_format", "aspect_sep_text")
    max_len = cfg.get("max_len", 128)
    use_uncertainty = isinstance(va_head, VAUncertaintyHead)
    loader = build_dimasr_dataloader(
        data, tokenizer, batch_size=cfg.get("batch_size", 16),
        shuffle=False, max_len=max_len, input_format=input_fmt,
        llm_sidecar=llm_sidecar)

    preds = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            h = encoder(ids, mask)
            h = apply_feature_fusion(h, batch, fusion_module, device)

            if use_uncertainty:
                va, sigma = va_head.predict_with_sigma(h)
                va, sigma = va.cpu(), sigma.cpu()
            else:
                va = va_head.predict(h).cpu()
                sigma = None

            if va_norm_stats is not None:
                va = va.clone()
                va[:, 0] = va[:, 0] * va_norm_stats["v_std"] + va_norm_stats["v_mean"]
                va[:, 1] = va[:, 1] * va_norm_stats["a_std"] + va_norm_stats["a_mean"]

            for i, idx in enumerate(batch["idx"]):
                s = data[idx]
                p = {
                    "id": s["id"],
                    "aspect": s["aspect"],
                    "aspect_index": s["aspect_index"],
                    "sample_aspects": s["sample_aspects"],
                    "v_pred": va[i, 0].item(),
                    "a_pred": va[i, 1].item(),
                }
                if sigma is not None:
                    p["sigma_v"] = sigma[i, 0].item()
                    p["sigma_a"] = sigma[i, 1].item()
                if s.get("v") is not None:
                    p["v_true"] = s["v"]
                    p["a_true"] = s["a"]
                preds.append(p)
    return preds
