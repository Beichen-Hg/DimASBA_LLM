"""HuggingFace encoder with configurable pooling and optional multi-layer aggregation."""
import torch
import torch.nn as nn


class ScalarMix(nn.Module):
    """Learned scalar mixture of transformer layers (ELMo/AllenNLP-style).

    Computes: gamma * sum_i(softmax(w)_i * layer_i)
    Only adds n_layers + 1 parameters.
    """
    def __init__(self, n_layers: int, do_layer_norm: bool = False):
        super().__init__()
        self.n_layers = n_layers
        self.weights = nn.Parameter(torch.zeros(n_layers))
        self.gamma = nn.Parameter(torch.ones(1))
        self.do_layer_norm = do_layer_norm

    def forward(self, layers: list[torch.Tensor]) -> torch.Tensor:
        """layers: list of (B, T, D) tensors, one per transformer layer."""
        normed_weights = torch.softmax(self.weights, dim=0)
        mixed = torch.zeros_like(layers[0])
        for i, layer in enumerate(layers):
            if self.do_layer_norm:
                layer = torch.nn.functional.layer_norm(
                    layer, layer.shape[-1:])
            mixed = mixed + normed_weights[i] * layer
        return self.gamma * mixed


class Encoder(nn.Module):
    """Shared encoder: HF model + pooling."""

    def __init__(self, model_name: str = "bert-base-uncased", pooling: str = "mean",
                 hidden_dim: int = 768, encoder_dropout: float = 0.0,
                 layer_aggregation: bool = False, layer_norm_mix: bool = False):
        super().__init__()
        self.pooling = pooling
        self.hidden_dim = hidden_dim
        self.layer_aggregation = layer_aggregation
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(model_name)
        self.hidden_dim = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(encoder_dropout) if encoder_dropout > 0 else None
        if layer_aggregation:
            n_layers = self.backbone.config.num_hidden_layers + 1  # +1 for embedding layer
            self.scalar_mix = ScalarMix(n_layers, do_layer_norm=layer_norm_mix)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.layer_aggregation:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                output_hidden_states=True)
            # hidden_states: tuple of (n_layers+1) tensors, each (B, T, D)
            all_layers = list(out.hidden_states)
            hidden = self.scalar_mix(all_layers)
        else:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state

        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            # mean pooling
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

        if self.dropout is not None:
            pooled = self.dropout(pooled)
        return pooled


def build_encoder(cfg: dict):
    """返回 (encoder, tokenizer, hidden_dim)"""
    from transformers import AutoTokenizer
    enc_cfg = cfg.get("encoder", {})
    name = enc_cfg.get("model_name", "bert-base-uncased")
    layer_agg_cfg = cfg.get("layer_aggregation", {})
    enc = Encoder(
        model_name=name,
        pooling=enc_cfg.get("pooling", "mean"),
        encoder_dropout=cfg.get("encoder_dropout", 0.0),
        layer_aggregation=layer_agg_cfg.get("enabled", False),
        layer_norm_mix=layer_agg_cfg.get("layer_norm", False),
    )

    # D26: Apply LoRA if enabled
    lora_cfg = cfg.get("lora", {})
    if lora_cfg.get("enabled", False):
        from peft import LoraConfig, get_peft_model, TaskType

        lora_config = LoraConfig(
            r=lora_cfg.get("rank", 8),
            lora_alpha=lora_cfg.get("alpha", 16),
            target_modules=lora_cfg.get("target_modules", ["query", "value"]),
            lora_dropout=lora_cfg.get("dropout", 0.1),
            bias=lora_cfg.get("bias", "none"),
            task_type=TaskType.FEATURE_EXTRACTION,
        )

        # Apply LoRA to the backbone
        enc.backbone = get_peft_model(enc.backbone, lora_config)

        # Print trainable parameters info
        trainable_params = sum(p.numel() for p in enc.backbone.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in enc.backbone.parameters())
        print(f"LoRA: trainable params: {trainable_params:,} / {all_params:,} "
              f"({100 * trainable_params / all_params:.2f}%)")

    tok = AutoTokenizer.from_pretrained(name)
    return enc, tok, enc.hidden_dim
