"""D37: Variance Improvement Methods - 集成模块

集成三种方差改进方法：
1. Variance Regularization (方差正则化)
2. Quantile Regression (分位数回归)
3. Heteroscedastic Modeling (异方差建模)
"""
import torch
import torch.nn as nn
from .variance_regularization import variance_regularization_loss
from .quantile_regression import multi_quantile_loss
from .heteroscedastic import HeteroscedasticVAHead, heteroscedastic_loss


class D37Config:
    """D37 配置"""
    def __init__(self):
        # 方差正则化
        self.var_reg_enabled = True
        self.var_reg_weight = 0.1
        self.var_reg_mode = "std"  # "ratio" | "diff" | "std"
        self.var_reg_focus_dim = 1  # 只对 Arousal

        # 分位数回归
        self.quantile_enabled = True
        self.quantile_weight = 0.2
        self.quantiles = [0.1, 0.5, 0.9]
        self.quantile_focus_dim = 1  # 只对 Arousal

        # 异方差建模
        self.heteroscedastic_enabled = False  # 默认关闭，需要修改架构
        self.logvar_init = -1.0


def compute_d37_loss(pred, target, config, mu=None, logvar=None):
    """
    计算 D37 组合损失

    Args:
        pred: 预测值 (batch, 2) - 用于 MSE/Quantile/VarReg
        target: 真值 (batch, 2)
        config: D37Config
        mu: 异方差均值 (batch, 2) - 可选
        logvar: 异方差对数方差 (batch, 2) - 可选

    Returns:
        total_loss: 总损失
        loss_dict: 各组件损失字典
    """
    loss_dict = {}

    # 主损失
    if config.heteroscedastic_enabled and mu is not None and logvar is not None:
        # 使用异方差损失
        l_main = heteroscedastic_loss(mu, logvar, target)
        loss_dict["heteroscedastic"] = l_main.item()
    else:
        # 使用 MSE 损失
        l_main = torch.nn.functional.mse_loss(pred, target)
        loss_dict["mse"] = l_main.item()

    total_loss = l_main

    # 辅助损失 1: 方差正则化
    if config.var_reg_enabled:
        l_var = variance_regularization_loss(
            pred, target,
            focus_dim=config.var_reg_focus_dim,
            mode=config.var_reg_mode
        )
        total_loss = total_loss + config.var_reg_weight * l_var
        loss_dict["var_reg"] = l_var.item()

    # 辅助损失 2: 分位数回归
    if config.quantile_enabled:
        l_quantile = multi_quantile_loss(
            pred, target,
            quantiles=config.quantiles,
            focus_dim=config.quantile_focus_dim
        )
        total_loss = total_loss + config.quantile_weight * l_quantile
        loss_dict["quantile"] = l_quantile.item()

    return total_loss, loss_dict


# 使用示例
if __name__ == "__main__":
    # 配置
    config = D37Config()
    config.var_reg_enabled = True
    config.quantile_enabled = True
    config.heteroscedastic_enabled = False

    # 模拟数据
    batch_size = 32
    pred = torch.randn(batch_size, 2) * 0.5 + 5.0
    target = torch.randn(batch_size, 2) * 1.0 + 5.0

    # 计算损失
    total_loss, loss_dict = compute_d37_loss(pred, target, config)

    print(f"Total loss: {total_loss:.4f}")
    print(f"Loss components: {loss_dict}")
