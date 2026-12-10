import random
from copy import deepcopy
from math import ceil, cos, pi
import torch
from .model import StagedUpdateCropStateEstimator, final_options
from .schema import TRAITS
from .sampling import stable_rng
from .metrics import ValidationMetrics
from .losses import final_objective


def batches(units, size, *, seed=None, epoch=0):
    order = list(units)
    if seed is not None:
        stable_rng(seed, epoch, "training-order").shuffle(order)
    return [order[i:i+size] for i in range(0, len(order), size)]


def lr_at(update, steps, options):
    warm = ceil(steps * options["warmup"])
    if update <= warm:
        return options["lr"] * update / warm
    progress = (update - warm - (warm == 0)) / max(1, steps - warm - (warm == 0))
    return options["min_lr"] + (options["lr"] - options["min_lr"]) * (1 + cos(pi * progress)) / 2


@torch.no_grad()
def evaluate(model, data, options, callback=None):
    model.eval()
    metric = ValidationMetrics(TRAITS, data.scales)
    for group in batches(data.unit_order, options["batch"]):
        batch = data.batch(group)
        values = model.predict(batch).float()
        metric.add(values, batch.labels, group)
        if callback:
            callback(batch, values)
    return metric.finish()
def fit(train, validation, seed):
    """Fit the final CPU/FP32 model and return the validation-selected model and its epoch."""
    options = final_options()
    torch.set_num_threads(options["cpu_threads"])
    random.seed(seed)
    torch.manual_seed(seed)
    if train.scales != validation.scales:
        raise ValueError("Both partitions must use the training scales")
    values, valid = train.cpu["labels"], train.cpu["valid"]
    centers = torch.stack([values[..., i][valid[..., i]].mean() for i in range(4)])
    scales = torch.tensor([train.scales[name] for name in TRAITS])
    if not torch.isfinite(centers).all() or not (torch.isfinite(scales) & (scales > 0)).all():
        raise ValueError("Each training trait requires a finite center and positive scale")
    sizes = {name: v.shape[-1] for name, v in train.data.items()}
    model = StagedUpdateCropStateEstimator(sizes, centers, scales)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=options["lr"], weight_decay=options["weight_decay"], fused=False)
    total = ceil(len(train.index) / options["batch"]) * options["epochs"]
    best_score, best_epoch, best_state = float("inf"), None, None
    updates = 0
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        horizons = options["short_horizons"] if epoch <= options["warm_epochs"] else options["long_horizons"]
        for group in batches(train.unit_order, options["batch"], seed=seed, epoch=epoch):
            updates += 1
            for group_params in optimizer.param_groups:
                group_params["lr"] = lr_at(updates, total, options)
            optimizer.zero_grad(set_to_none=True)
            batch = train.batch(group)
            keep, anchors = train.training_plan(group, seed, epoch, options, horizons)
            terms = final_objective(model, batch, keep, anchors, horizons, options)
            supervised, auxiliary = terms.weighted(options, epoch)
            (supervised + auxiliary).backward()
            torch.nn.utils.clip_grad_norm_(params, options["clip"], foreach=True, error_if_nonfinite=True)
            optimizer.step()
            model.update_teacher(options["ema"])
        metrics = evaluate(model, validation, options)
        if metrics["score_traits"] != 4:
            raise ValueError("Validation requires observations of all four traits")
        if epoch >= options["best_from"] and metrics["score"] < best_score:
            best_score, best_epoch = metrics["score"], epoch
            best_state = deepcopy(model.state_dict())
        if best_epoch is not None and epoch >= options["early_from"] and epoch-best_epoch >= options["patience"]:
            break
    if best_state is None:
        raise ValueError("No finite validation score")
    model.load_state_dict(best_state)
    return model.eval(), best_epoch
