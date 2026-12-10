"""Supervised, open-loop, predictive representation and dynamic objectives."""
from dataclasses import dataclass, replace
from contextlib import contextmanager
from torch import nn

import torch
from torch.nn import functional as F

from .schema import SOURCES


def masked_mean(value, mask):
    mask = mask.expand_as(value)
    return value.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def trait_error(prediction, truth, valid, scale, options):
    y = truth.float().masked_fill(~valid, 0)
    x = prediction.float().masked_fill(~valid, 0)
    physical = (x - y) / scale
    if options["trait_loss"] == "asinh":
        transformed = torch.asinh(x / scale) - torch.asinh(y / scale)
        cost = 0.6 * physical.square() + 0.4 * transformed.square()
    elif options["trait_loss"] == "mse":
        cost = physical.square()
    else:
        cost = F.smooth_l1_loss(physical, torch.zeros_like(physical), reduction="none", beta=options["huber"])
    return cost.masked_fill(~valid, 0)


def trait_mean(cost, valid, options):
    axes = tuple(range(cost.ndim - 1))
    count = valid.sum(axes)
    means = cost.sum(axes) / count.clamp_min(1)
    weight = means.new_tensor(options["trait_weights"]) * (count > 0)
    return (means * weight).sum() / weight.sum().clamp_min(1)


@dataclass(frozen=True)
class TrainTerms:
    supervised: torch.Tensor
    forecast_traits: torch.Tensor
    normal: torch.Tensor
    pre_phone: torch.Tensor
    jepa: torch.Tensor
    alignment: torch.Tensor
    variance: torch.Tensor
    observed_scale: torch.Tensor
    pairs: torch.Tensor
    relative_pairs: torch.Tensor
    future_targets: torch.Tensor

    def weighted(self, options, epoch):
        early = epoch <= options["warm_epochs"]
        factor = options["warm_aux"] if early else 1.0
        supervised = self.supervised + self.forecast_traits * options["future_weight"]
        auxiliary = (self.jepa * options["jepa_weight"] + self.alignment * options["alignment_weight"]
                     + self.variance * options["variance_weight"]) * factor
        return supervised, auxiliary


def objective(model, batch, keep, anchors, horizons, options):
    observed = model(batch, keep)
    actual = batch.labels
    valid = actual.valid
    scale = model.scale
    normal = trait_mean(trait_error(observed.normal_traits, actual.values, valid, scale, options), valid, options)
    received = batch.available & keep
    pre_valid = valid & received[..., -1, None]
    pre = trait_mean(trait_error(observed.pre_phone, actual.values, pre_valid, scale, options), pre_valid, options)
    forecast = normal.new_zeros(())
    jepa = normal.new_zeros(())
    pairs, relative_count = [], normal.new_zeros((), dtype=torch.long)
    future_count = torch.zeros_like(model.scale, dtype=torch.long)
    r, a = anchors.nonzero(as_tuple=True)
    states, future, live = (None, None, None)
    if r.numel() and horizons:
        states, bounded, valid_time = model.open_loop(observed, batch, r, a, max(horizons))
        columns = torch.as_tensor(horizons, device=r.device) - 1
        states, future, live = states[:, columns], bounded[:, columns], valid_time[:, columns]
        valid_future = valid[r[:, None], future] & live[..., None]
        estimate = model.decode(states)
        costs = trait_error(estimate, actual.values[r[:, None], future], valid_future, scale, options)
        future_count = valid_future.sum((0, 1))
        forecast = trait_mean(costs, valid_future, options)

    alignment, variance, stds, criteria = [], [], [], []
    with torch.no_grad():
        teacher = {name: model.teacher[name](batch.frames[name], batch.day.shape) for name in SOURCES}
    beta = options["jepa_huber"]
    for i, name in enumerate(SOURCES):
        source = observed.encoded[name]
        matched = received[..., i, None]
        count = matched.sum().clamp_min(1)
        mean = source.masked_fill(~matched, 0).sum((0, 1)) / count
        deviation = (((source - mean).square().masked_fill(~matched, 0).sum((0, 1)) / count) + 1e-5).sqrt()
        variance.append(F.relu(0.45 - deviation).mean())
        stds.append(deviation.detach().mean())
        state = observed.after_remote if name == "PHONE" else observed.prior
        aligns = F.smooth_l1_loss(model.readouts[name](state).float(), teacher[name], reduction="none", beta=beta)
        alignment.append(masked_mean(aligns, matched))
        if name == "PHONE" or states is None:
            continue
        pred = model.readouts[name](states).float()
        target = teacher[name][r[:, None], future]
        valid_pairs = batch.available[r[:, None], future, i] & live
        pairs.append(valid_pairs.sum(0))
        costs = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
        absolute = masked_mean(costs, valid_pairs[..., None])
        if name == "STA" and options["relative_weight"]:
            previous = model.readouts[name](observed.posterior[r, a]).detach().float()[:, None]
            difference = target - teacher[name][r, a][:, None]
            same_segment = batch.segment[r[:, None], future] == batch.segment[r, a][:, None]
            valid_relative = valid_pairs & received[r, a, i][:, None] & same_segment
            rel = F.smooth_l1_loss(pred - previous, difference, reduction="none", beta=beta)
            relative_count = valid_relative.sum()
            weight = options["relative_weight"] * (relative_count > 0)
            absolute = (absolute + weight * masked_mean(rel, valid_relative[..., None])) / (1 + weight)
        criteria.append(absolute)
    if criteria:
        jepa = torch.stack(criteria).mean()
    supervised = (normal + options["pre_weight"] * pre) / (1 + options["pre_weight"])
    pair_tensor = torch.stack(pairs) if pairs else torch.zeros((4,len(horizons)), dtype=torch.long, device=r.device)
    return TrainTerms(supervised, forecast, normal, pre, jepa, torch.stack(alignment).mean(),
                      torch.stack(variance).mean(), torch.stack(stds), pair_tensor, relative_count, future_count)



def pairs(batch, trait):
    valid = batch.labels.valid[...,trait] & batch.active
    time = torch.arange(valid.shape[1],device=valid.device)[None].expand_as(valid)
    history = torch.where(valid,time,-1).cummax(1).values
    previous = torch.cat((torch.full_like(history[:,:1],-1),history[:,:-1]),1)
    row,end = torch.where(valid & previous.ge(0))
    start = previous[row,end]
    gap = batch.day[row,end]-batch.day[row,start]
    return row,start,end,gap


def change_error(prediction, batch, trait, scale):
    row,a,b,gap = pairs(batch,trait)
    truth = batch.labels.values[...,trait]
    pred = prediction[...,trait]
    # Square-root scaling tempers the influence of long gaps while keeping the physical change target.
    weight = (10/gap.clamp_min(1)).sqrt().clamp(.6,1.45)
    residual = ((pred[row,b]-pred[row,a])-(truth[row,b]-truth[row,a]))/scale * weight
    return F.smooth_l1_loss(residual,torch.zeros_like(residual),reduction="sum",beta=.5)/max(len(a),1)


@contextmanager
def deterministic_readout(model):
    layers = [m for m in model.heads.modules() if isinstance(m, nn.Dropout)]
    state = [m.training for m in layers]
    try:
        for m in layers:
            m.train(False)
        yield
    finally:
        for m, prior in zip(layers, state, strict=True):
            m.train(prior)


class PreparedObjective:
    def __init__(self, model, result):
        self.model = model
        self.result = result

    def __call__(self, batch, keep):
        return self.result

    def __getattr__(self, name):
        return getattr(self.model, name)


def final_objective(model, batch, keep, anchors, horizons, options):
    keys=("agb_delta","agb_delta_pre","dvs_delta","dvs_process","dvs_revision")
    if not any(options[k] for k in keys):
        return objective(model,batch,keep,anchors,horizons,options)
    stages=model(batch,keep)
    base=objective(PreparedObjective(model,stages),batch,keep,anchors,horizons,options)
    with deterministic_readout(model):
        posterior = model.decode(stages.posterior)
        prephone = model.decode(stages.after_remote) if options["agb_delta_pre"] else None
        prior = model.decode(stages.prior) if options["dvs_process"] or options["dvs_revision"] else None
    added = posterior.new_zeros(())
    if options["agb_delta"]:
        added = added + options["agb_delta"] * change_error(posterior,batch,1,model.scale[1])
    if options["agb_delta_pre"]:
        added = added + options["agb_delta_pre"] * change_error(prephone,batch,1,model.scale[1])
    if options["dvs_delta"]:
        added = added + options["dvs_delta"] * change_error(posterior,batch,3,model.scale[3])
    if prior is not None:
        live = batch.active[:,1:] & batch.active[:,:-1]
        preceding, predicted, prior = posterior[:,:-1,3],posterior[:,1:,3],prior[:,1:,3]
        process = F.relu((preceding-prior-.005)/.06).square()
        added = added + options["dvs_process"]*(process*live).sum()/live.sum().clamp_min(1)
        if options["dvs_revision"]:
            actual = batch.labels.values[:,1:,3]
            valid = batch.labels.valid[:,1:,3]
            actual = torch.where(valid, actual, 0)
            helps = valid & ((predicted.detach()-actual).abs() < (prior.detach()-actual).abs())
            receives = (batch.available[:,1:] & keep[:,1:]).any(-1) & live
            excess = F.relu((preceding-predicted-.02)/.06).square()
            influence = torch.where(helps,.15,1.)
            added = added + options["dvs_revision"]*(influence*excess*receives).sum()/receives.sum().clamp_min(1)
    return replace(base, supervised=base.supervised+added)
