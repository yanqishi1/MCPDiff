import argparse
import json
import os
import pickle
import warnings
from datetime import datetime
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import models

import utils

try:
    from cryptography.utils import CryptographyDeprecationWarning
    warnings.filterwarnings("ignore", category=CryptographyDeprecationWarning)
except Exception:
    pass


DATASET_DEFAULTS = {
    "PLACENTAL": {
        "dir_candidates": [os.path.join("dataset", "PLACENTAL")],
        "train_candidates": ["PLACENTAL_train.pkl", "train.pkl"],
        "test_candidates": ["PLACENTAL_test.pkl", "test.pkl"],
    },
    "APTOS": {
        "dir_candidates": [os.path.join("dataset", "APTOS")],
        "train_candidates": ["APTOS_train.pkl", "train.pkl"],
        "test_candidates": ["APTOS_test.pkl", "test.pkl"],
    },
    "ISIC": {
        "dir_candidates": [os.path.join("dataset", "ISIC")],
        "train_candidates": ["ISIC_train.pkl", "train.pkl"],
        "test_candidates": ["ISIC_test.pkl", "test.pkl"],
    },
    "Morph": {
        "dir_candidates": [os.path.join("dataset", "Morph")],
        "train_candidates": ["Morph_train.pkl", "train.pkl"],
        "test_candidates": ["Morph_test.pkl", "test.pkl"],
    },
    "CHM_100": {
        "dir_candidates": [os.path.join("dataset", "CHM_100"), os.path.join("dataset", "CHM_100_rebuilt")],
        "train_candidates": ["CHM_100_train.pkl", "train.pkl"],
        "test_candidates": ["CHM_100_test.pkl", "test.pkl"],
    },
    "CHM_20": {
        "dir_candidates": [os.path.join("dataset", "CHM_20")],
        "train_candidates": ["CHM_20_train.pkl", "train.pkl"],
        "test_candidates": ["CHM_20_test.pkl", "test.pkl"],
    },
    "HerbalVision154": {
        "dir_candidates": [
            os.path.join("dataset", "HerbalVision154"),
            os.path.join("dataset", "HerbalVisionStandard154"),
        ],
        "train_candidates": [
            "HerbalVision154_train.pkl",
            "HerbalVisionStandard154_train.pkl",
            "train.pkl",
        ],
        "test_candidates": [
            "HerbalVision154_test.pkl",
            "HerbalVisionStandard154_test.pkl",
            "test.pkl",
        ],
    },
}


def build_config(args, dataset_info, num_classes):
    config = {
        "data": {
            "dataset": args.dataset,
            "traindata": dataset_info["train_data"],
            "testdata": dataset_info["test_data"],
            "num_classes": num_classes,
        },
        "training": {
            "n_epochs": args.epochs,
            "warmup_epochs": args.warmup_epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
        },
        "optim": {
            "optimizer": "Adam",
            "lr": args.lr,
            "min_lr": args.min_lr,
            "weight_decay": args.weight_decay,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "amsgrad": args.amsgrad,
            "eps": args.eps,
        },
    }
    return utils.dict2namespace(config)


def resolve_dataset_files(dataset_name):
    if dataset_name not in DATASET_DEFAULTS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    config = DATASET_DEFAULTS[dataset_name]
    for base_dir in config["dir_candidates"]:
        for train_name in config["train_candidates"]:
            train_path = os.path.join(base_dir, train_name)
            if not os.path.exists(train_path):
                continue
            for test_name in config["test_candidates"]:
                test_path = os.path.join(base_dir, test_name)
                if os.path.exists(test_path):
                    return {
                        "base_dir": base_dir,
                        "train_data": train_path,
                        "test_data": test_path,
                    }

    raise FileNotFoundError(
        f"Dataset files not found for {dataset_name}. "
        f"Checked: {config['dir_candidates']}"
    )


def infer_num_classes(train_pkl_path):
    with open(train_pkl_path, "rb") as f:
        data_list = pickle.load(f)
    labels = {int(item["label"]) for item in data_list}
    return len(labels)


def _create_with_pretrained(model_fn, weights_enum=None):
    if weights_enum is not None:
        try:
            return model_fn(weights=weights_enum.DEFAULT)
        except Exception:
            pass
    try:
        return model_fn(weights="DEFAULT")
    except Exception:
        return model_fn(pretrained=True)


def build_model(name, num_classes):
    key = name.lower()
    if key in ("resnet", "resnet18"):
        model = _create_with_pretrained(models.resnet18, getattr(models, "ResNet18_Weights", None))
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key == "resnet50":
        model = _create_with_pretrained(models.resnet50, getattr(models, "ResNet50_Weights", None))
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key == "resnet101":
        model = _create_with_pretrained(models.resnet101, getattr(models, "ResNet101_Weights", None))
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key in ("vit", "vit_b16", "vit_b_16"):
        model = _create_with_pretrained(models.vit_b_16, getattr(models, "ViT_B_16_Weights", None))
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if key in ("mobilenet", "mobilenet_v3_large"):
        model = _create_with_pretrained(
            models.mobilenet_v3_large, getattr(models, "MobileNet_V3_Large_Weights", None)
        )
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if key in ("efficientnet", "efficientnet_b0"):
        model = _create_with_pretrained(
            models.efficientnet_b0, getattr(models, "EfficientNet_B0_Weights", None)
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if key in ("efficientnet_b3", "efficientnetb3"):
        model = _create_with_pretrained(
            models.efficientnet_b3, getattr(models, "EfficientNet_B3_Weights", None)
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if key in ("dinov3"):
        model_name = "convnext_large.dinov3_lvd1689m"
        # DINOv3 是 self-supervised backbone
        backbone = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0  # ❗非常重要：当 encoder 用
        )

        classifier = nn.Sequential(
            backbone,
            nn.Linear(backbone.num_features, num_classes)
        )

        return classifier
    if key in ("mclip2"):
        model_name = "fastvit_mci2.apple_mclip2_dfndr2b"
        # DINOv3 是 self-supervised backbone
        backbone = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0  # ❗非常重要：当 encoder 用
        )

        classifier = nn.Sequential(
            backbone,
            nn.Linear(backbone.num_features, num_classes)
        )

        return classifier

    raise ValueError(f"Unsupported model: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Eval", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


def main():
    parser = argparse.ArgumentParser(description="Compare image classification models.")
    parser.add_argument("--dataset", default="HerbalVision154",
                        choices=["PLACENTAL", "APTOS", "ISIC", "Morph", "CHM_100", "CHM_20", "HerbalVision154"])
    parser.add_argument("--model", default="vit",
                        help=("Model name: vit, resnet18, resnet50, mobilenet, efficientnet; "
                              "or any timm model (e.g. convnextv2_tiny, swinv2_tiny_window8_256, "
                              "maxvit_tiny, eva02_tiny_patch14_224)."))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--amsgrad", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    args = parser.parse_args()

    utils.set_random_seed(args.seed)
    dataset_info = resolve_dataset_files(args.dataset)
    num_classes = infer_num_classes(dataset_info["train_data"])
    config = build_config(args, dataset_info, num_classes)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    _, train_dataset, test_dataset = utils.get_dataset(args, config)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.model, config.data.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.optim.lr,
        weight_decay=config.optim.weight_decay,
        betas=(config.optim.beta1, config.optim.beta2),
        amsgrad=config.optim.amsgrad,
        eps=config.optim.eps,
    )

    date_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{config.data.dataset}_{args.model}_{date_tag}"
    run_dir = os.path.join("checkpoints", "compare_experiments", run_name)
    os.makedirs(run_dir, exist_ok=True)

    params_path = os.path.join(run_dir, "params.json")
    log_path = os.path.join(run_dir, "train.log")
    best_ckpt_path = os.path.join(run_dir, "best.pth")

    save_json(
        {
            "dataset": config.data.dataset,
            "train_data": config.data.traindata,
            "test_data": config.data.testdata,
            "num_classes": config.data.num_classes,
            "model": args.model,
            "device": str(device),
            "epochs": config.training.n_epochs,
            "warmup_epochs": config.training.warmup_epochs,
            "batch_size": config.training.batch_size,
            "num_workers": config.training.num_workers,
            "optimizer": "Adam",
            "lr": config.optim.lr,
            "min_lr": config.optim.min_lr,
            "weight_decay": config.optim.weight_decay,
            "beta1": config.optim.beta1,
            "beta2": config.optim.beta2,
            "eps": config.optim.eps,
            "amsgrad": config.optim.amsgrad,
            "seed": args.seed,
        },
        params_path,
    )

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("epoch,lr,train_loss,train_acc,test_loss,test_acc\n")

    best_acc = -1.0
    for epoch in range(config.training.n_epochs):
        lr = utils.adjust_learning_rate(optimizer, epoch + 1, config)
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(
                f"{epoch + 1},{lr:.6f},{train_loss:.6f},{train_acc:.2f},{test_loss:.6f},{test_acc:.2f}\n"
            )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": args.model,
                    "dataset": config.data.dataset,
                    "num_classes": config.data.num_classes,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_acc": best_acc,
                },
                best_ckpt_path,
            )

        print(
            f"Epoch {epoch + 1}/{config.training.n_epochs} | "
            f"lr {lr:.6f} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.2f} | "
            f"best acc {best_acc:.2f}"
        )


if __name__ == "__main__":
    main()
