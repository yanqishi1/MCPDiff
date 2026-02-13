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

The following code is coming soon...
