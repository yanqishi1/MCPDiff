# OutStanding Idea

## 1.Triplet Loss
将相同类别的生成向量拉近，将不同类别的生成向量拉远

### BatchTripletLoss（Online Batch Triplet Loss）总结
- **输入/输出**
  - **输入**：`f_pred`（形状 `[B, D]` 的特征向量），`y_true`（支持 one-hot `[B, C]` 或类别索引 `[B]`）
  - **输出**：一个标量 loss（`torch.Tensor`）
- **核心做法**
  - 先计算 batch 内两两距离矩阵 \(D(i,j)\)
  - 对每个样本作为 **Anchor**：
    - **Hardest Positive**：在同类样本里选距离最大的正样本距离 \(D(A,P_{hard})\)
    - **Easiest Negative**：在异类样本里选距离最小的负样本距离 \(D(A,N_{easy})\)
  - Triplet Loss：
    \[
    \mathcal{L}=\max\left(0,\ D(A,P_{hard}) - D(A,N_{easy}) + \text{margin}\right)
    \]
  - 若某个 anchor 在当前 batch 中找不到正样本或负样本，会被过滤；若全部过滤则返回 0。
- **支持的 distance**
  - **euclidean**：平方欧氏距离（实现为 `torch.cdist(..., p=2).pow(2)`）
  - **cosine**：余弦距离（实现为 \(1-\cos(\cdot)\)）
- **作用**
  - 约束表征空间“类内更近、类间更远”，提升特征可分性；适合度量学习/检索/以及你这里“生成向量/预测向量”的特征对齐。
- **使用方式（典型写法）**
  - 初始化：`loss_fn = BatchTripletLoss(margin=0.5, distance_metric='euclidean')`
  - 前向：`loss = loss_fn(f_pred, y_true)`

### 实验结果记录表（Triplet Loss）
| distance type | labdma(margin) | accuracy |
|---|---:|---:|
| euclidean | 0.1 | 78.12% |
| cosine | 0.3 | 79.93% |
| cosine | 0.5 | 79.25% |
| cosine | 0.7 | 79.15% |
| cosine | 1.0 | 79.88% |

## 2. 简单特征融合
### 主要内容
$$
  fusion = globalWeight * globalFeature + (1-globalWeight)*localFeature
$$
变化globalWeight的曲线如下
![img.png](scripts/img.png)

### 实验结果记录表
| globalWeight停止变化的epoch  | accuracy |
|--------------------------:|--:|
| 100                 | 79.05% |
| 200                 | 79.64% |
| 300                 |  79.54% |

## 3. 交叉注意力
```python
class HierarchicalAttentionFusion(nn.Module):
    def __init__(self, global_dim, local_dim, num_heads=8):
        super().__init__()
        
        # 全局-局部交叉注意力
        self.global_local_attn = nn.MultiheadAttention(
            embed_dim=global_dim, num_heads=num_heads, batch_first=True
        )
        
        # 自适应权重学习
        self.weight_learner = nn.Sequential(
            nn.Linear(global_dim + local_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2),  # 输出全局和局部特征的权重
            nn.Softmax(dim=-1)
        )
    
    def forward(self, global_feat, local_feat, timestep):
        """
        global_feat: [batch, global_dim]
        local_feat: [batch, num_patches, local_dim]
        """
        batch_size = global_feat.shape[0]
        
        # 1. 时间步感知的权重调整
        # 早期时间步更关注全局特征，后期更关注局部特征
        if timestep > 0.7 * self.max_timestep:
            global_weight = 0.8
            local_weight = 0.2
        elif timestep > 0.3 * self.max_timestep:
            global_weight = 0.5
            local_weight = 0.5
        else:
            global_weight = 0.2
            local_weight = 0.8
        
        # 2. 全局特征与局部特征的交互
        # 将全局特征扩展为查询，局部特征作为键值
        global_expanded = global_feat.unsqueeze(1)  # [batch, 1, global_dim]
        attended_local, _ = self.global_local_attn(
            query=global_expanded,
            key=local_feat,
            value=local_feat
        )
        
        # 3. 自适应加权融合
        combined = torch.cat([
            global_feat * global_weight,
            attended_local.squeeze(1) * local_weight
        ], dim=-1)
        
        return combined
```



### 实验结果


## 4. 门控注意力
```python
class SpatialAdaptiveGating(nn.Module):
    def __init__(self, num_patches):
        super().__init__()
        self.spatial_gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
                nn.Sigmoid()
            ) for _ in range(num_patches)
        ])
        
    def forward(self, global_feat, local_feats):
        """
        根据全局特征动态选择重要的局部区域
        """
        gates = []
        for i, gate_net in enumerate(self.spatial_gates):
            # 结合全局特征判断该局部区域的重要性
            gate_input = torch.cat([global_feat, local_feats[:, i]], dim=-1)
            gate_value = gate_net(gate_input)
            gates.append(gate_value)
        
        gates = torch.stack(gates, dim=1)  # [batch, num_patches, 1]
        
        # 应用门控
        gated_local = local_feats * gates
        
        # 加权求和
        weighted_local = torch.sum(gated_local, dim=1)
        
        return weighted_local, gates
```
另一个版本
```python
class GatedFusion(nn.Module):
    def __init__(self, global_dim, local_dim, hidden_dim):
        super().__init__()
        self.global_proj = nn.Linear(global_dim, hidden_dim)
        self.local_proj = nn.Linear(local_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, 2)
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, global_feat, local_feats):
        global_proj = self.global_proj(global_feat)
        local_proj = self.local_proj(local_feats.mean(dim=1))  # 先对局部特征池化

        combined = torch.cat([global_proj, local_proj], dim=-1)
        gate_weights = F.softmax(self.gate(combined), dim=-1)  # [batch, 2]

        fused = self.fusion(combined)
        output = gate_weights[:, 0:1] * global_proj + gate_weights[:, 1:2] * local_proj + fused

        return output
```

## 5. DCG特征提取优化
### Version1
DCG中的global feature用的resnet22，然后对输出的特征再加一个1*1卷积算global feature

改成用transformer来直接计算特征，当做全局，也不需要后面再1*1卷积


#### 实验结果

Max accuracy: 40.09%

### Version2
改成用transformer模块需要大量的预训练
因此使用ViT模型中的Transformer模块作为全局特征提取器，并使用预训练参数


#### 实验结果
效果很差劲，Max accuracy:39.99%

### Version3

使用efficientNet替代DCG中的resnet，提取特征

efficienetNet要先预训练100个epoch



| 模块             | 数据集            | triplet Loss | cross_attention | 识别率    |
|----------------|----------------| ------------ | --------------- |--------|
| EfficientNetB5 | HerberVison154 | √            | √               | -      |
| EfficientNetB3 | HerberVison154 | √            | √               | 94.16% |
| EfficientNetB0 | HerberVison154 | √            | √               | 93.25% |
| EfficientNetB0 | HerberVison154 | ×            | √               | 93.09% |
| ResNet101      | HerberVison154 | ×            | ×               | 91.71% |
| ResNet50       | HerberVison154 | ×            | ×               | 91.76% |
| EfficientNetB3 | CHM100         | √            | √               | 82.81% |
| EfficientNetB0 | CHM100         | √            | √               | 80.66% |
| ResNet50       | CHM100         | √            | ×               | 79.93% |
| ResNet50       | CHM100         | ×            | √               | 79.64% |
| ResNet50       | CHM100         | ×            | ×               | 78.16% |
| EfficientNetB3 | morph          | √           | √               | 97.49% |
| EfficientNetB0 | morph          | √           | √               | 95.76% |
| ResNet50       | morph          | √           | √               | 95.16% |
| ResNet50       | morph          | ×            | ×               | 94.18% |


对比实验


| 模型             | 数据集            | 识别率    |
|----------------|----------------|--------|
| ViT            | HerberVison154 | 89.28% |
| ResNet18       | HerberVison154 | 77.22% |
| ResNet50       | HerberVison154 | 92.78% |
| ResNet101      | HerberVison154 | -      |
| efficientNetB0 | HerberVison154 | -      |
| efficientNetB3 | HerberVison154 | -      |
| mobilenetV3    | HerberVison154 | -      |
| MambaVision   | HerberVison154 | -      |
| DAMamba   | HerberVison154 | -      |


2026.1.11~1.18
热图、feature->三维、二维（每一类一个颜色） 散点图



## DiffMiC-V2

2026.1.19~
1. 为什么不用DiffMiC-V2
2. DiffMiC-V2