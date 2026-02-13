import torch
import torch.nn as nn
import torch.nn.functional as F

class BatchTripletLoss(nn.Module):
    """
    在线批次三元组损失 (Online Batch Triplet Loss)
    用于确保相同类别的特征距离更近，不同类别的特征距离更远。
    
    参数:
        margin (float): 裕度 (alpha)，即 D(A, N) 必须比 D(A, P) 大的最小距离。
        distance_metric (str): 用于计算距离的核函数/距离度量。支持 'euclidean' (欧氏距离) 或 'cosine' (余弦距离)。
    """
    def __init__(self, margin: float = 0.5, distance_metric: str = 'euclidean'):
        super(BatchTripletLoss, self).__init__()
        self.margin = margin
        
        # 定义距离计算函数
        if distance_metric == 'euclidean':
            # 使用平方欧氏距离，计算更高效且梯度稳定
            self.distance_func = lambda x: torch.cdist(x, x, p=2).pow(2)
        elif distance_metric == 'cosine':
            # 余弦距离 (1 - 余弦相似度)，确保相似度高时距离小
            self.distance_func = lambda x: 1 - F.cosine_similarity(x.unsqueeze(1), x.unsqueeze(0), dim=2)
        else:
            raise ValueError(f"不支持的距离度量: {distance_metric}. 请选择 'euclidean' 或 'cosine'.")
        
    def forward(self, f_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        计算批次三元组损失。
        
        Args:
            f_pred (torch.Tensor): 模型预测特征向量，形状为 (batch_size, feature_dim)。
                                    在 DiffMIC 中通常是 $y_0$ 或 $f_{pred}$。
            y_true (torch.Tensor): 真实标签，可以是 One-Hot (batch_size, class_num) 或 
                                    类别索引 (batch_size)。本实现假设为 One-Hot。
                                    
        Returns:
            torch.Tensor: 计算得到的标量三元组损失。
        """
        # 1. 确保 y_true 是类别索引 (如果输入是 One-Hot)
        if y_true.dim() > 1 and y_true.size(1) > 1:
            # 从 One-Hot 转换为类别索引
            labels = torch.argmax(y_true, dim=1)
        else:
            labels = y_true.squeeze()
            
        batch_size = labels.size(0)
        
        # 2. 计算所有样本对之间的距离矩阵 (D(i, j))
        # shape: (batch_size, batch_size)
        pairwise_dist = self.distance_func(f_pred)

        # 3. 确定正样本对和负样本对的掩码
        
        # 类别相等矩阵 (Is_Equal): (batch_size, batch_size)
        # element (i, j) 为 True, 如果 labels[i] == labels[j]
        labels_equal = (labels.unsqueeze(1) == labels.unsqueeze(0))
        
        # 正样本掩码: 排除对角线 (自己和自己)
        # (i, j) 为 True, 如果 i != j 且 labels[i] == labels[j]
        mask_positive = labels_equal.triu(diagonal=1) # triu(1) 取上三角，排除对角线
        
        # 负样本掩码: 类别不相等
        # (i, j) 为 True, 如果 labels[i] != labels[j]
        mask_negative = labels_equal.logical_not()
        
        
        # --- 4. 在线三元组挖掘 (Semi-Hard Mining) ---
        
        # 4a. 挖掘最难的正样本距离 (Hardest Positive)
        # 对于每个 Anchor (行 i), 找到其所有正样本中最远的距离 D(A, P_hard)
        
        # 仅保留正样本对的距离
        dist_positive_only = pairwise_dist.masked_fill(mask_positive.logical_not(), float('-inf'))
        
        # 找到每一行 (Anchor) 的最远正样本距离
        # shape: (batch_size, 1)
        hardest_positive_dist, _ = dist_positive_only.max(dim=1, keepdim=True)
        
        # 4b. 挖掘最容易的负样本距离 (Semi-Hard/Hard Negative)
        # 对于每个 Anchor (行 i), 找到其所有负样本中最近的距离 D(A, N_easy)
        
        # 仅保留负样本对的距离
        dist_negative_only = pairwise_dist.masked_fill(mask_negative.logical_not(), float('inf'))
        
        # 找到每一行 (Anchor) 的最近负样本距离 (Easiest Negative)
        # shape: (batch_size, 1)
        easiest_negative_dist, _ = dist_negative_only.min(dim=1, keepdim=True)

        
        # 5. 计算三元组损失
        
        # Triplet Loss = max(0, D(A, P_hard) - D(A, N_easy) + margin)
        # 这里的 Triplet Mining 是针对每个 Anchor 找一个 Hard P 和一个 Easy N/Hard N
        
        # 由于我们使用 (Hardest Positive, Easiest Negative) 的组合，这实际上更接近 Hard Mining
        # Loss shape: (batch_size, 1)
        losses = F.relu(hardest_positive_dist - easiest_negative_dist + self.margin)

        # 6. 过滤掉没有正样本/负样本的 Anchor (虽然 Hardest/Easiest 的操作通常会处理好 inf/-inf)
        # 过滤掉 distance 为 -inf (无正样本) 或 inf (无负样本) 的行。
        # 在实际应用中，如果 batch_size 太小可能出现这种情况。
        
        # 检查哪些 Anchor 有效 (有正样本且有负样本)
        is_valid_anchor = (hardest_positive_dist != float('-inf')) & (easiest_negative_dist != float('inf'))
        
        # 仅对有效的 Anchor 计算损失
        valid_losses = losses[is_valid_anchor].squeeze()
        
        if valid_losses.numel() == 0:
            # 如果没有有效的 Triplet 被挖掘，则 Loss 为 0
            return torch.tensor(0.0, device=f_pred.device, dtype=f_pred.dtype)
        
        # 7. 返回平均损失
        return valid_losses.mean()


if __name__ == '__main__':
    # 示例用法
    
    # 假设特征维度是 100 (DiffMIC的 $y_0$ 或 $f_{pred}$ 维度)
    FEATURE_DIM = 100
    # 批次大小
    BATCH_SIZE = 16
    
    # 1. 模拟模型预测特征 f_pred
    # 假设前 8 个是类别 0, 后 8 个是类别 1 (只是为了保证有正负样本)
    f_pred = torch.randn(BATCH_SIZE, FEATURE_DIM, requires_grad=True)
    
    # 2. 模拟真实标签 y_true (One-Hot 形式)
    labels_idx = torch.cat([torch.zeros(BATCH_SIZE // 2), torch.ones(BATCH_SIZE // 2)]).long()
    num_classes = 2
    y_true_one_hot = F.one_hot(labels_idx, num_classes=num_classes).float()

    # 3. 初始化 Triplet Loss 模块
    # 使用欧氏距离，裕度设置为 0.5
    triplet_loss_euclidean = BatchTripletLoss(margin=0.5, distance_metric='euclidean')
    # 使用余弦距离，裕度设置为 0.2
    triplet_loss_cosine = BatchTripletLoss(margin=0.2, distance_metric='cosine')

    # 4. 计算损失
    loss_euc = triplet_loss_euclidean(f_pred, y_true_one_hot)
    loss_cos = triplet_loss_cosine(f_pred, y_true_one_hot)

    print(f"特征形状 (f_pred.shape): {f_pred.shape}")
    print(f"标签形状 (y_true_one_hot.shape): {y_true_one_hot.shape}")
    print(f"欧氏距离 Triplet Loss: {loss_euc.item():.4f}")
    print(f"余弦距离 Triplet Loss: {loss_cos.item():.4f}")

    # 5. 验证梯度 (确保可以反向传播)
    loss_euc.backward()
    print(f"特征的梯度是否计算: {f_pred.grad is not None}")
    
    # 6. 模拟一个极端情况 (所有样本都是同一类别)
    # 此时应该没有有效的 Positive 样本，Loss 应该为 0 或 Nan (取决于实现)
    labels_all_zero = torch.zeros(BATCH_SIZE).long()
    y_true_all_zero = F.one_hot(labels_all_zero, num_classes=2).float()
    loss_zero_class = triplet_loss_euclidean(f_pred, y_true_all_zero)
    print(f"\n所有样本同类别时的 Triplet Loss: {loss_zero_class.item():.4f}")