"""D37b: Quantile Regression Loss

分位数回归，预测条件分布的多个分位数。
理论基础：Koenker & Bassett (1978) "Regression Quantiles"
"""
import torch
import torch.nn as nn


def quantile_loss(pred, target, quantile=0.5):
    """
    单个分位数的损失函数

    Args:
        pred: 预测值 (batch,)
        target: 真值 (batch,)
        quantile: 分位数 τ ∈ (0, 1)

    Returns:
        loss: scalar

    公式: L_τ = max(τ(y - ŷ), (τ - 1)(y - ŷ))
    """
    error = target - pred
    loss = torch.max(quantile * error, (quantile - 1) * error)
    return loss.mean()


def multi_quantile_loss(pred, target, quantiles=[0.1, 0.5, 0.9], focus_dim=1):
    """
    多分位数损失（使用单个预测值）

    Args:
        pred: 预测值 (batch, 2) - [V, A]
        target: 真值 (batch, 2)
        quantiles: 分位数列表
        focus_dim: 0=V, 1=A, None=both

    Returns:
        loss: scalar
    """
    if focus_dim is not None:
        pred = pred[:, focus_dim]
        target = target[:, focus_dim]

    losses = []
    for q in quantiles:
        l_q = quantile_loss(pred, target, quantile=q)
        losses.append(l_q)

    return torch.stack(losses).mean()


class QuantileHead(nn.Module):
    """
    多分位数预测头（可选，用于显式预测多个分位数）
    """
    def __init__(self, hidden_dim, n_quantiles=3):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, 2) for _ in range(n_quantiles)
        ])
        self.n_quantiles = n_quantiles

    def forward(self, h):
        """
        Args:
            h: hidden states (batch, hidden_dim)

        Returns:
            quantiles: (batch, 2, n_quantiles)
        """
        outputs = [head(h) for head in self.heads]
        return torch.stack(outputs, dim=-1)


# 使用示例
if __name__ == "__main__":
    batch_size = 32
    pred = torch.randn(batch_size, 2) * 0.5 + 5.0
    target = torch.randn(batch_size, 2) * 1.0 + 5.0

    # 单分位数损失
    loss_median = quantile_loss(pred[:, 1], target[:, 1], quantile=0.5)
    print(f"Median quantile loss: {loss_median:.4f}")

    # 多分位数损失
    loss_multi = multi_quantile_loss(pred, target, focus_dim=1)
    print(f"Multi-quantile loss: {loss_multi:.4f}")
