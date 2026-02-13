# MCPDiff

本仓库实现 **Multi-branch Conditional Probability-guided Denoising Diffusion Model (MCPDiff)**，用于图像分类任务。

代码以基于扩散模型的条件引导分类框架为基础，并在辅助分类器/引导分支上做了多分支扩展。

## 环境依赖

推荐使用 conda：

```bash
conda env create -f environment.yml
conda activate mcpmic
```

或使用 pip：

```bash
pip install -r requirements.txt
```

## 数据集

本项目当前使用/适配的数据集：

- **CHM-100**
- **HerbalVision154（首创）**
- **Morph50**

数据划分通过 `.pkl` 文件读取：每个 `.pkl` 是一个 Python list，其中每个元素为

```python
{"img_root": "path/to/image.jpg", "label": int_label}
```

### CHM-100

建议目录结构（按类别放子目录即可，真正读取以 `.pkl` 中的路径为准）：

```
dataset/CHM_100/
  <class_name_or_id>/...
  CHM_100_train.pkl
  CHM_100_test.pkl
```

对应配置：`configs/CHM_100.yml`

### HerbalVision154（标准 train/test 目录）

本仓库中提供了一个标准化的目录示例（`dataset/HerbalVisionStandard154`）：

```
dataset/HerbalVisionStandard154/
  train/<class_name>/*.jpg
  test/<class_name>/*.jpg
  HerbalVisionStandard154_train.pkl
  HerbalVisionStandard154_test.pkl
  label_map.json
```

对应配置：`configs/HerbalVision154.yml`

注意：如果你本地使用的是 `dataset/HerbalVision154/...`（或 `.pkl` 文件名不同），请相应修改 `configs/HerbalVision154.yml` 里的 `traindata` / `testdata` 路径。

### Morph50

建议目录结构：

```
dataset/morph50/
  <class_name_or_id>/...
  morph50_train.pkl
  morph50_test.pkl
```

对应配置：`configs/morph.yml`

## 训练与测试

入口脚本为 `main.py`。

- 训练时会将日志与配置快照写入：`--exp <EXP_DIR>/logs/<DOC>/split_<SPLIT>/`
- 程序内部会自动将 `--doc` 追加 `/split_<SPLIT>`，因此建议 `--doc` 取简短名字（如数据集名）。

### 训练

CHM-100：

```bash
python main.py --device 0 --thread 8 --loss diffmic_conditional \
  --config configs/CHM_100.yml \
  --exp checkpoints/mcpdiff_chm100 \
  --doc CHM_100 \
  --n_splits 1 --split 1
```

HerbalVision154：

```bash
python main.py --device 0 --thread 8 --loss diffmic_conditional \
  --config configs/HerbalVision154.yml \
  --exp checkpoints/mcpdiff_hv154 \
  --doc HerbalVision154 \
  --n_splits 1 --split 1
```

Morph50：

```bash
python main.py --device 0 --thread 8 --loss diffmic_conditional \
  --config configs/morph.yml \
  --exp checkpoints/mcpdiff_morph50 \
  --doc Morph50 \
  --n_splits 1 --split 1
```

### 测试

测试时需要将 `--config` 指向对应实验的 `logs/` 目录，并保持 `--doc` 与训练一致：

```bash
python main.py --device 0 --thread 8 --loss diffmic_conditional \
  --config checkpoints/mcpdiff_chm100/logs/ \
  --exp checkpoints/mcpdiff_chm100 \
  --doc CHM_100 \
  --n_splits 1 --split 1 \
  --test --eval_best
```

## 常用可选项

- 选择引导/辅助分类器：`--aux_cls_model {dcg, dcg_transformer, dcg_efficientnet}`
- Triplet loss：`--use_triplet_loss --triplet_distance {euclidean, cosine} --lambda_triplet <float>`
- ViT 全局分支：`--global_vit_variant {vit_b_32,vit_b_16,vit_l_32,vit_l_16}`
- EfficientNet 全局分支：`--global_effnet_variant {efficientnet_b0,...}`
- 无交互运行（自动覆盖已有实验目录）：`--ni`

## 致谢

代码参考/借鉴：XzwHan/CARD、CompVis/stable-diffusion、WuJunde/MedSegDiff、nyukat/GMIC。
