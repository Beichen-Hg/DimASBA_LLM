"""
Adversarial language-invariant representation learning for cross-lingual VA prediction.

Adds a language discriminator that tries to predict language from representations.
The encoder is trained to fool the discriminator (gradient reversal).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversalLayer(torch.autograd.Function):
    """
    Gradient Reversal Layer from DANN paper.
    Forward: identity
    Backward: multiply gradient by (1 - 2*lambda)
    - lambda=0: grad * 1 (normal forward)
    - lambda=0.5: grad * 0 (no gradient)
    - lambda=1: grad * -1 (full reversal)
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Correct formula: (1 - 2*lambda) * grad
        # lambda=0 → grad, lambda=1 → -grad
        return grad_output * (1.0 - 2.0 * ctx.lambda_), None


def gradient_reversal(x, lambda_=1.0):
    """
    Apply gradient reversal to input tensor.

    Args:
        x: input tensor
        lambda_: gradient reversal strength

    Returns:
        output tensor (same as input in forward pass)
    """
    return GradientReversalLayer.apply(x, lambda_)


class LanguageDiscriminator(nn.Module):
    """
    Language discriminator for adversarial training.
    Takes encoder representations and predicts language ID.
    """
    def __init__(self, hidden_dim, num_languages, dropout=0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_languages)
        )

    def forward(self, x, lambda_=1.0):
        """
        Args:
            x: encoder representations [batch, hidden_dim]
            lambda_: gradient reversal strength
        Returns:
            language logits [batch, num_languages]
        """
        # Apply gradient reversal
        x_reversed = GradientReversalLayer.apply(x, lambda_)
        return self.classifier(x_reversed)


def compute_adversarial_loss(encoder_output, lang_ids, discriminator, lambda_adv=1.0):
    """
    Compute adversarial language discrimination loss.

    Args:
        encoder_output: [batch, hidden_dim]
        lang_ids: [batch] language IDs (0=zho, 1=eng, 2=jpn, etc.)
        discriminator: LanguageDiscriminator module
        lambda_adv: gradient reversal strength

    Returns:
        loss: scalar adversarial loss
        acc: language classification accuracy (for monitoring)
    """
    # Get language predictions
    lang_logits = discriminator(encoder_output, lambda_adv)

    # Cross-entropy loss
    loss = F.cross_entropy(lang_logits, lang_ids)

    # Compute accuracy for monitoring
    with torch.no_grad():
        pred_langs = lang_logits.argmax(dim=1)
        acc = (pred_langs == lang_ids).float().mean()

    return loss, acc
