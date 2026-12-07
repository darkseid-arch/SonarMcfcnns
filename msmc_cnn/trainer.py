"""Training / evaluation loops, including progressive fine-tuning (Fig. 10)."""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import SegMetricMeter
from .utils import (
    AverageMeter,
    count_trainable,
    save_checkpoint,
    set_trainable_by_patterns,
)


def build_optimizer(model: nn.Module, cfg: Dict) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("no trainable parameters - check fine-tuning patterns")
    name = cfg.get("optimizer", "sgd").lower()
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("weight_decay", 1e-3))
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=lr, momentum=cfg.get("momentum", 0.9),
            weight_decay=wd, nesterov=True,
        )
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {name!r}")


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Dict, steps_per_epoch: int
):
    name = cfg.get("lr_scheduler", "poly").lower()
    if name == "poly":
        total = max(int(cfg.get("epochs", 80)) * steps_per_epoch, 1)
        power = float(cfg.get("lr_power", 0.9))

        def poly_lr(step):
            return (1.0 - step / total) ** power

        return torch.optim.lr_scheduler.LambdaLR(optimizer, poly_lr)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.get("step_size", 20), gamma=cfg.get("gamma", 0.1)
        )
    if name in ("none", "constant"):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    raise ValueError(f"Unsupported scheduler: {name!r}")


def _to_device(batch, device):
    image, mask = batch
    return image.to(device, non_blocking=True), mask.to(device, non_blocking=True)


@torch.no_grad()
def predict_mask(model: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Return integer class predictions for a batch of images."""

    probs = model.predict(image)
    if probs.shape[1] == 1:
        return (probs[:, 0] > 0.5).long()
    return probs.argmax(dim=1)


@torch.no_grad()
def tiled_logits(model, image, device, tile_size=256):
    if tile_size < 16:
        raise ValueError("tile_size must be >=16")
    if image.shape[0] != 1:
        raise ValueError("Tiled evaluation requires batch size 1")
    h, w = image.shape[-2:]
    stride = max(1, tile_size // 2)
    def starts(length):
        return sorted(set(range(0, max(0, length-tile_size)+1, stride)) | {max(0,length-tile_size)})
    output, weights = None, torch.zeros(1,1,h,w)
    for top in starts(h):
        for left in starts(w):
            patch = image[...,top:top+tile_size,left:left+tile_size]
            ph,pw = patch.shape[-2:]
            patch = torch.nn.functional.pad(patch,(0,max(0,16-pw),0,max(0,16-ph)))
            logits = model(patch.to(device))[...,:ph,:pw].float().cpu()
            if output is None:output=torch.zeros(1,logits.shape[1],h,w)
            output[...,top:top+ph,left:left+pw] += logits
            weights[...,top:top+ph,left:left+pw] += 1
    return output / weights.clamp_min(1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 2,
    ignore_index: int = 255,
    tile_size: int = 0,
) -> Dict[str, float]:
    """Evaluate one pass; returns PA / MA / MIU / FWIU from Eqs. (6)-(9)."""

    was_training = model.training
    model.eval()
    meter = SegMetricMeter(num_classes=num_classes, ignore_index=ignore_index)
    loss_meter = AverageMeter()
    t0 = time.time()

    import copy
    eval_criterion = copy.deepcopy(criterion).cpu() if tile_size else criterion
    for batch in loader:
        if tile_size:
            image, mask = batch
            mask = mask.cpu()
            logits = tiled_logits(model,image,device,tile_size)
        else:
            image, mask = _to_device(batch, device)
            logits = model(image)
        loss = eval_criterion(logits, mask)
        loss_meter.update(loss.item(), image.size(0))
        if logits.shape[1] == 1:
            pred = (torch.sigmoid(logits) > 0.5).long()[:, 0]
        else:
            pred = logits.argmax(dim=1)
        target = mask[:, 0] if mask.dim() == 4 and mask.size(1) == 1 else mask
        meter.update(pred, target)

    scores = meter.compute()
    scores["loss"] = loss_meter.avg
    scores["time"] = time.time() - t0
    if was_training:
        model.train()
    return scores


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler=None,
    amp: bool = False,
    grad_clip: Optional[float] = None,
    log_every: int = 50,
) -> float:
    model.train()
    loss_meter = AverageMeter()
    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for i, batch in enumerate(loader):
        image, mask = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with (torch.cuda.amp.autocast() if use_amp else nullcontext()):
            logits = model(image)
            loss = criterion(logits, mask)
        scaler.scale(loss).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        loss_meter.update(loss.item(), image.size(0))
        if log_every and (i + 1) % log_every == 0:
            print(f"    batch {i + 1}/{len(loader)}  loss={loss_meter.avg:.4f}")

    return loss_meter.avg


class Trainer:
    """Standard single-stage trainer."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        criterion: nn.Module,
        cfg: Dict,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.cfg = cfg
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.optimizer = build_optimizer(model, cfg)
        self.scheduler = build_scheduler(
            self.optimizer, cfg, max(len(train_loader), 1)
        )

    def fit(self, epochs: Optional[int] = None) -> Dict[str, float]:
        epochs = epochs or int(self.cfg.get("epochs", 80))
        best_miu = -1.0
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            loss = train_one_epoch(
                self.model, self.train_loader, self.criterion, self.optimizer,
                self.device, self.scheduler,
                amp=bool(self.cfg.get("amp", False)),
            )
            row = {"epoch": epoch, "train_loss": loss}
            if self.val_loader is not None:
                scores = evaluate(
                    self.model, self.val_loader, self.criterion, self.device,
                    num_classes=int(self.cfg.get("num_classes", 2)),
                    ignore_index=int(self.cfg.get("ignore_index", 255)),
                    tile_size=int(self.cfg.get("eval_tile",0)),
                )
                row.update(scores)
                if scores["MIU"] > best_miu:
                    best_miu = scores["MIU"]
                    save_checkpoint(
                        os.path.join(self.checkpoint_dir, "best.pth"),
                        self.model, self.optimizer, epoch,
                        {"scores": scores},
                    )
            history.append(row)
            print(
                f"Epoch {epoch:03d}/{epochs}  loss={loss:.4f}  "
                + (
                    f"PA={row.get('PA', 0):.2f} MIU={row.get('MIU', 0):.2f} "
                    f"FWIU={row.get('FWIU', 0):.2f}"
                    if self.val_loader is not None else ""
                )
                + f"  {time.time() - t0:.1f}s"
            )

        save_checkpoint(
            os.path.join(self.checkpoint_dir, "last.pth"),
            self.model, self.optimizer, epochs,
        )
        return history[-1] if history else {}


def progressive_fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    criterion: nn.Module,
    cfg: Dict,
    device: torch.device,
    checkpoint_dir: str = "checkpoints",
) -> List[Dict[str, float]]:
    """Execute the three-stage progressive fine-tuning of Fig. 10.

    Stage 1 trains only randomly initialised layers, stage 2 progressively
    unfreezes the convolution layers, stage 3 trains the whole network.
    """

    train_cfg = cfg.get("train", {})
    stages = cfg.get("progressive", {}).get("stages", [])
    if not stages:
        return []

    os.makedirs(checkpoint_dir, exist_ok=True)
    results = []
    for stage in stages:
        patterns = stage.get("trainable", ["all"])
        names = set_trainable_by_patterns(model, patterns)
        print(
            f"\n[progressive] stage '{stage.get('name')}': "
            f"{count_trainable(model):,} trainable params "
            f"({len(names)} tensors)"
        )
        stage_cfg = dict(train_cfg)
        stage_cfg["epochs"] = stage.get("epochs", train_cfg.get("epochs", 30))
        stage_cfg["lr"] = stage.get("lr", train_cfg.get("lr", 1e-3))
        trainer = Trainer(
            model, train_loader, val_loader, criterion, stage_cfg, device,
            checkpoint_dir=os.path.join(checkpoint_dir, stage.get("name", "stage")),
        )
        final = trainer.fit()
        results.append({"stage": stage.get("name"), **final})
    return results


__all__ = [
    "build_optimizer", "build_scheduler", "predict_mask", "evaluate",
    "train_one_epoch", "Trainer", "progressive_fit",
]
