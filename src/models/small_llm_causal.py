"""Decoder-only small LLM builder for generative VA SFT."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _resolve_torch_dtype(name: str | None):
    if not name or name == "auto":
        return None
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"unsupported torch_dtype: {name}")
    return mapping[name]


def _trainable_ratio(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_ratio": trainable / max(total, 1),
    }


def _resolve_quantization_config(llm_cfg: dict, device) -> tuple[BitsAndBytesConfig | None, object | None]:
    quant_cfg = llm_cfg.get("quantization", {})
    load_in_4bit = bool(quant_cfg.get("load_in_4bit", llm_cfg.get("load_in_4bit", False)))
    if not load_in_4bit:
        return None, None

    if device is None or device.type != "cuda":
        raise ValueError("4-bit QLoRA requires an explicit CUDA device")

    compute_dtype = _resolve_torch_dtype(
        quant_cfg.get("bnb_4bit_compute_dtype", llm_cfg.get("torch_dtype", "bf16"))
    ) or torch.bfloat16
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
    )
    device_map = quant_cfg.get("device_map")
    if device_map is None:
        device_map = {"": device.index if device.index is not None else 0}
    return config, device_map


def build_small_llm_causal(cfg: dict, device=None):
    llm_cfg = cfg.get("small_llm", {})
    model_name = (
        llm_cfg.get("model_path")
        or llm_cfg.get("model_name")
        or cfg.get("encoder", {}).get("model_name")
    )
    if not model_name:
        raise ValueError("small_llm.model_name/model_path is required")

    common_kwargs = {
        "trust_remote_code": llm_cfg.get("trust_remote_code", False),
        "local_files_only": llm_cfg.get("local_files_only", False),
    }
    tokenizer = AutoTokenizer.from_pretrained(model_name, **common_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs = dict(common_kwargs)
    dtype = _resolve_torch_dtype(llm_cfg.get("torch_dtype", "auto"))
    quantization_config, device_map = _resolve_quantization_config(llm_cfg, device)
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    attn_impl = llm_cfg.get("attn_implementation")
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = device_map
        model_kwargs["low_cpu_mem_usage"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.config, "use_cache", None) is not None:
        model.config.use_cache = False

    gradient_checkpointing = bool(llm_cfg.get("gradient_checkpointing", False))
    if quantization_config is not None:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
        )
    elif gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = cfg.get("lora", {})
    if lora_cfg.get("enabled", False):
        from peft import LoraConfig, TaskType, get_peft_model

        peft_cfg = LoraConfig(
            r=lora_cfg.get("rank", 16),
            lora_alpha=lora_cfg.get("alpha", 32),
            target_modules=lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            lora_dropout=lora_cfg.get("dropout", 0.05),
            bias=lora_cfg.get("bias", "none"),
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, peft_cfg)

    model._proposal_kbit_training = quantization_config is not None

    stats = _trainable_ratio(model)
    logger.info(
        "SmallLLM causal backbone ready: model=%s trainable=%s/%s (%.4f) kbit=%s",
        model_name,
        stats["trainable_params"],
        stats["total_params"],
        stats["trainable_ratio"],
        quantization_config is not None,
    )
    return model, tokenizer


def freeze_small_llm_causal_layers(model, freeze_until: int = 0):
    if freeze_until <= 0:
        return

    base_model = getattr(model, "model", model)
    inner_model = getattr(base_model, "model", base_model)
    layers = getattr(inner_model, "layers", None)
    if layers is None and hasattr(inner_model, "decoder") and hasattr(inner_model.decoder, "layers"):
        layers = inner_model.decoder.layers

    for attr in ("embed_tokens", "wte", "embeddings"):
        emb = getattr(inner_model, attr, None)
        if emb is not None:
            for param in emb.parameters():
                param.requires_grad = False

    if layers is None:
        logger.warning("freeze_small_llm_causal_layers: cannot find decoder layers")
        return

    n_frozen = 0
    for i, layer in enumerate(layers):
        if i < freeze_until:
            for param in layer.parameters():
                param.requires_grad = False
            n_frozen += 1
    logger.info("SmallLLM causal partial freeze: %s/%s layers frozen", n_frozen, len(layers))
