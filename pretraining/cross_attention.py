import torch
import torch.nn as nn


class HierarchicalAttentionFusion(nn.Module):
    """
    简化版"交叉注意力"：不再做特征级注意力，只根据 epoch 计算
    global_weight 和 local_weight，并返回两者加权的分类结果。

    目标：
    - global_weight 在 epoch=0 时为 0.9，随训练线性下降到 epoch=max_epoch 时为 0.5
    - local_weight = 1 - global_weight
    - 返回值：global_weight * y_global + local_weight * y_local
    """

    def __init__(self, max_epoch: int = None):
        super().__init__()
        self.max_epoch = max_epoch

    def _compute_global_weight(self, epoch) -> float:
        """
        使用 epoch 计算 global_weight，
        使其从 0.9 线性下降到 0.5。
        """
        if (
            epoch is None
            or self.max_epoch is None
            or self.max_epoch <= 0
        ):
            return 0.5

        # 将 epoch 归一化到 [0, 1]
        if isinstance(epoch, torch.Tensor):
            e_norm = epoch.float().mean() / float(self.max_epoch)
        else:
            e_norm = float(epoch) / float(self.max_epoch)

        e_norm = max(0.0, min(1.0, float(e_norm)))

        # 线性插值：e_norm=0 -> 0.9, e_norm=1 -> 0.5
        g_w = 0.9 + (0.5 - 0.9) * e_norm
        # 再做一次截断，保证数值在 [0.5, 0.9] 内
        g_w = max(0.5, min(0.9, float(g_w)))
        return g_w

    def forward(
        self,
        y_global: torch.Tensor,
        y_local: torch.Tensor,
        epoch=None,
    ) -> torch.Tensor:
        """
        y_global: [B, C] 全局分支分类输出
        y_local:  [B, C] 局部分支分类输出
        epoch: 当前训练轮次，可选
        """
        global_weight = self._compute_global_weight(epoch)  # 标量
        local_weight = 1.0 - global_weight

        return global_weight * y_global + local_weight * y_local


