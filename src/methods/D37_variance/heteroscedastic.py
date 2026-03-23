"""D37c: Heteroscedastic Regression

异方差回归，同时预测均值和方差。
理论基础：经典回归分析中的异方差建模 + Negative Gaussian Log-Likelihood
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HeteroscedasticVAHead(nn.Module):
    """
    异方差 VA 回归头，同时预测均值和对数方差
    """
    def __init__(self, hidden_dim, logvar_init=-1.0):
        """
        Args:
            hidden_dim: 输入维度
            logvar_init: log(σ²) 初始化值，默认 -1.0 (σ ≈ 0.6)
        """
        super().__init__()
        self.mean_head = nn.Linear(hidden_dim, 2)  # 预测 (V, A)
        self.logvar_head = nn.Linear(hidden_dim, 2)  # 预测 log(σ²_V), log(σ²_A)

        # 初始化 logvar_head 的 bias
        nn.init.constant_(self.logvar_head.bias, logvar_init)

    def forward(self, h):
        """
        Args:
            h: hidden states (batch, hidden_dim)

        Returns:
            mu: 均值 (batch, 2)
            logvar: 对数方差 (batch, 2)
        """
        mu = self.mean_head(h)
        logvar = self.logvar_head(h)
        return mu, logvar

    def predict(self, h):
        """推理时只返回均值"""
        mu, _ = self.forward(h)
        return mu


def heteroscedastic_loss(mu, logvar, target):
    """
    Negative Gaussian Log-Likelihood Loss

    Args:
        mu: 预测均值 (batch, 2)
        logvar: 预测对数方差 (batch, 2)
        target: 真值 (batch, 2)

    Returns:
        loss: scalar

    公式: L = 0.5 * [log(σ²) + (y - μ)²/σ²]
         = 0.5 * [logvar + exp(-logvar) * (y - μ)²]
    """
    # 计算平方误差
    squared_error = (target - mu) ** 2

    # Negative log-likelihood
    # 0.5 * [log(σ²) + (y - μ)²/σ²]
    loss = 0.5 * (logvar + torch.exp(-logvar) * squared_error)

    return loss.mean()


# 使用示例
if __name__ == "__main__":
    batch_size = 32
    hidden_dim = 1024

    # 创建模型
    head = HeteroscedasticVAHead(hidden_dim)

    # 模拟输入
    h = torch.randn(batch_size, hidden_dim)
    target = torch.randn(batch_size, 2) * 1.0 + 5.0

    # 前向传播
    mu, logvar = head(h)

    # 计算损失
    loss = heteroscedastic_loss(mu, logvar, target)

    print(f"Mu shape: {mu.shape}")
    print(f"LogVar shape: {logvar.shape}")
    print(f"Loss: {loss:.4f}")
    print(f"Predicted std (A): {torch.exp(0.5 * logvar[:, 1]).mean():.4f}")
