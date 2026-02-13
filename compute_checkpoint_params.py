import os

import warnings
import torch
from torch import nn
from torchvision import models
import yaml

from model import ConditionalModel
from pretraining.dcg import DCG as AuxCls
from pretraining.dcg_transformer import DCG_Transformer
from pretraining.dcg_efficientnet import DCG_EfficientNet

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module=r"torchvision\.models\._utils",
)

def count_params_from_state(state_dict):
    total = 0
    for tensor in state_dict.values():
        if hasattr(tensor, "numel"):
            total += tensor.numel()
    return total


def _find_best_ckpts(root):
    ckpts = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name == "best.pth":
                ckpts.append(os.path.join(dirpath, name))
    return sorted(ckpts)


def _format_millions(value):
    return f"{value / 1_000_000:.3f}M"


def _safe_create(model_fn):
    try:
        return model_fn(weights=None)
    except TypeError:
        return model_fn(pretrained=False)


def _build_model(name, num_classes):
    key = str(name).lower()
    if key in ("resnet", "resnet18"):
        model = _safe_create(models.resnet18)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key == "resnet50":
        model = _safe_create(models.resnet50)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key == "resnet101":
        model = _safe_create(models.resnet101)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key in ("vit", "vit_b16", "vit_b_16"):
        model = _safe_create(models.vit_b_16)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if key in ("mobilenet", "mobilenet_v3_large"):
        model = _safe_create(models.mobilenet_v3_large)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if key in ("efficientnet", "efficientnet_b0"):
        model = _safe_create(models.efficientnet_b0)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if key in ("efficientnet_b3", "efficientnetb3"):
        model = _safe_create(models.efficientnet_b3)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported model: {name}")


def _compute_flops(model, input_size):
    try:
        from fvcore.nn import FlopCountAnalysis
    except Exception:
        FlopCountAnalysis = None
    if FlopCountAnalysis is not None:
        try:
            dummy = torch.zeros(input_size)
            return int(FlopCountAnalysis(model, dummy).total())
        except Exception:
            return None

    try:
        from thop import profile
    except Exception as exc:
        raise RuntimeError(
            "FLOPs computation requires fvcore or thop. "
            "Install one of them to enable FLOPs."
        ) from exc
    try:
        dummy = torch.zeros(input_size)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return int(flops)
    except Exception:
        return None


def _load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.unsafe_load(f)


def _find_config_near_checkpoint(ckpt_path):
    path_norm = os.path.normpath(ckpt_path)
    if "configs" not in path_norm:
        return None
    ckpt_root = path_norm.split("configs")[0].rstrip(os.sep)
    candidates = []
    for dirpath, _, filenames in os.walk(ckpt_root):
        if "config.yml" in filenames:
            candidates.append(os.path.join(dirpath, "config.yml"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def _build_model_from_ckpt_path(ckpt_path, meta, device):
    config_path = _find_config_near_checkpoint(ckpt_path)
    if not config_path:
        return None
    config = _load_config(config_path)

    model_type = "diffusion"
    if "aux_ckpt" in os.path.basename(ckpt_path):
        model_type = "aux"
    if meta.get("model_type"):
        model_type = meta["model_type"]

    if model_type == "diffusion":
        return ConditionalModel(config, guidance=config.diffusion.include_guidance).to(device)
    aux_cls_model = getattr(config, "aux_cls_model", "dcg_transformer")
    if aux_cls_model == "dcg":
        return AuxCls(config).to(device)
    if aux_cls_model == "dcg_transformer":
        return DCG_Transformer(config).to(device)
    if aux_cls_model == "dcg_efficientnet":
        return DCG_EfficientNet(config).to(device)
    return None


def _extract_state_and_meta(data):
    if isinstance(data, (list, tuple)) and data:
        return data[0], {}
    if isinstance(data, dict):
        if "model_state" in data:
            return data["model_state"], data
        if "state_dict" in data:
            return data["state_dict"], data
        return data, data
    raise ValueError("Unsupported checkpoint format.")


def compute_params(ckpt_path=None, ckpt_root=None, input_size=(1, 3, 224, 224), compute_flops=True, device="cpu"):
    if ckpt_root:
        if not os.path.isdir(ckpt_root):
            raise FileNotFoundError(f"ckpt_root not found: {ckpt_root}")
        ckpt_paths = _find_best_ckpts(ckpt_root)
    else:
        if not ckpt_path:
            raise ValueError("ckpt_path is required when ckpt_root is not provided.")
        ckpt_paths = [ckpt_path]

    if not ckpt_paths:
        raise FileNotFoundError("No checkpoint files found.")

    results = []
    for path in ckpt_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ckpt_path not found: {path}")
        data = torch.load(path, map_location=device)
        state, meta = _extract_state_and_meta(data)
        total = count_params_from_state(state)
        flops = None
        if compute_flops:
            model_name = meta.get("model", "unknown")
            num_classes = int(meta.get("num_classes", 1))
            try:
                model = _build_model(model_name, num_classes)
            except Exception:
                model = _build_model_from_ckpt_path(path, meta, device)
            if model is not None:
                model.load_state_dict(state, strict=False)
                model.eval()
                flops = _compute_flops(model, input_size)
        results.append({
            "ckpt_path": path,
            "model": meta.get("model", "unknown"),
            "dataset": meta.get("dataset", "unknown"),
            "params": total,
            "params_m": _format_millions(total),
            "flops": flops,
            "flops_g": f"{flops / 1_000_000_000:.3f}G" if flops is not None else None,
        })
    return results



def main():
    demo_ckpts = [
        "checkpoints/dcg_effnetB0/logs/configs/HerbalVision154.yml/split_1/aux_ckpt_best.pth",
        "checkpoints/dcg_effnetB0/logs/configs/HerbalVision154.yml/split_1/ckpt_best.pth",
    ]
    results = []
    for path in demo_ckpts:
        if os.path.isfile(path):
            results.extend(compute_params(ckpt_path=path))
    total_params = sum(item["params"] for item in results)
    total_flops = sum(item["flops"] for item in results if item["flops"] is not None)
    for item in results:
        print(
            f"{item['ckpt_path']} | model={item['model']} | dataset={item['dataset']} | "
            f"params={item['params']} ({item['params_m']}) | "
            f"flops={item['flops']} ({item['flops_g']})"
        )
    print(f"TOTAL params={total_params} ({_format_millions(total_params)})")
    if total_flops:
        print(f"TOTAL flops={total_flops} ({total_flops / 1_000_000_000:.3f}G)")


if __name__ == "__main__":
    main()
