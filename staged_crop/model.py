"""Continuous diagonal latent dynamics with source updates and teacher forecasts."""
from copy import deepcopy
from dataclasses import dataclass, replace
from importlib.resources import files
import json
from math import log

import torch
from torch import nn
from torch.nn import functional as F

from .schema import SOURCES


VISUAL_COLUMNS = {"cls": (0,), "mean": (1,), "pair": (0, 1), "quadrants": (0, 2, 3, 4, 5),
                  "full": (0, 1, 2, 3, 4, 5, 6)}


def mlp(input_size, hidden, output, dropout=0.):
    return nn.Sequential(nn.Linear(input_size, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, output))


def affine_scan(a, b, initial):
    """Compose the recurrence z[t] = a[t] z[t-1] + b[t] in FP32, in causal order."""
    a, b = a.float(), b.float()
    step = 1
    while step < a.shape[1]:
        after = a[:, step:]
        b = torch.cat((b[:, :step], b[:, step:] + after * b[:, :-step]), dim=1)
        a = torch.cat((a[:, :step], after * a[:, :-step]), dim=1)
        step *= 2
    return a * initial[:, None].float() + b


def previous_states(state, initial):
    return torch.cat((initial.reshape(1, 1, -1).expand(state.shape[0], 1, -1), state[:, :-1]), 1)


class SourceEncoder(nn.Module):
    def __init__(self, name, input_size, width, options):
        super().__init__()
        image = name in {"STA", "PHONE"}
        columns = VISUAL_COLUMNS[options["phone_features"] if name == "PHONE" else options["station_features"]] if image else ()
        self.register_buffer("columns", torch.tensor(columns, dtype=torch.long), persistent=False)
        self.input_norm = options["visual_norm"]
        self.width = width
        self.name = name
        size = len(columns) * 768 if image else input_size
        if name == "PHONE":
            size += 4
        self.encode = mlp(size, options["adapter"], width, options["dropout"])
        self.feature_drop = nn.Dropout(options["feature_dropout"] if image else 0.)
        self.score = nn.Linear(width, 1, bias=False) if options["attention_pool"] else None
        if self.score is not None:
            nn.init.zeros_(self.score.weight)

    def forward(self, frame, shape):
        value = frame.values
        if self.columns.numel():
            value = value.index_select(1, self.columns).float()
            if self.input_norm:
                value = F.layer_norm(value, (value.shape[-1],))
            value = value.flatten(1)
        if frame.view is not None:
            value = torch.cat((value, F.one_hot(frame.view, 4).to(value.dtype)), -1)
        encoded = self.encode(self.feature_drop(value)).float()
        weight = encoded[:, :1].new_ones((len(encoded), 1)) if self.score is None else self.score(encoded).float().clamp(-5, 5).exp()
        cells = shape[0] * shape[1]
        denominator = encoded.new_zeros(cells, 1).index_add(0, frame.address, weight)
        pool = encoded.new_zeros(cells, self.width).index_add(0, frame.address, encoded * weight)
        return (pool / denominator.clamp_min(1e-8)).reshape(*shape, self.width)


@dataclass(frozen=True)
class FilteringOutput:
    posterior: torch.Tensor
    normal_traits: torch.Tensor
    pre_phone: torch.Tensor
    prior: torch.Tensor
    after_remote: torch.Tensor
    rates: torch.Tensor
    phone_gate: torch.Tensor
    encoded: dict[str, torch.Tensor]
    a: torch.Tensor
    b: torch.Tensor


class CropFilter(nn.Module):
    """A latent process and discrete sensor-dependent writes with separate phone correction."""
    def __init__(self, input_sizes, output_center, output_scale, options):
        super().__init__()
        width = options["width"]
        latent = options["embedding"]
        self.options = options
        self.register_buffer("center", output_center.float())
        self.register_buffer("scale", output_scale.float())
        self.source = nn.ModuleDict({name: SourceEncoder(name, input_sizes[name], latent, options) for name in SOURCES})
        self.teacher = deepcopy(self.source).requires_grad_(False)
        self.teacher.eval()
        clock_width = 8 if options["clock"] == "basis" else 3
        self.driver = mlp(clock_width, max(48, width // 2), width)
        self.target = nn.ModuleDict({name: nn.Linear(latent, width) for name in SOURCES})
        self.gates = nn.ModuleDict({name: mlp(latent + clock_width + 2, max(32, width // 2), width) for name in SOURCES})
        for name, gate in self.gates.items():
            nn.init.zeros_(gate[-1].weight)
            nn.init.constant_(gate[-1].bias, options["phone_bias"] if name == "PHONE" else options["remote_bias"])
        tau = torch.linspace(log(options["min_tau"]), log(options["max_tau"]), width)
        self.log_tau = nn.Parameter(tau)
        self.frequency = nn.Linear(clock_width, width) if options["phase_tau"] else None
        if self.frequency is not None:
            nn.init.zeros_(self.frequency.weight)
            nn.init.zeros_(self.frequency.bias)
        self.initial = nn.Parameter(torch.zeros(width))
        hidden = options["decoder"]
        self.head_norm = nn.LayerNorm(width) if options["readout_norm"] else nn.Identity()
        self.shared_head = nn.Linear(width, hidden)
        self.heads = nn.ModuleList(mlp(hidden, hidden // 2, 1, options["dropout"]) for _ in range(4))
        self.readouts = nn.ModuleDict({name: mlp(width, max(width, latent), latent) for name in SOURCES})

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum):
        torch._foreach_lerp_(list(self.teacher.parameters()), list(self.source.parameters()), 1 - momentum)

    def transitions(self, batch):
        clock, delta = batch.clocks(self.options["clock"])
        driver = self.driver(clock).float()
        tau = self.log_tau.float().clamp(log(0.35), log(200.)).exp()
        if self.frequency is not None:
            tau = tau * (self.frequency(clock).float().tanh() * 0.7).exp()
        a = (-delta[..., None] / tau).exp()
        a = torch.cat((a[:, :1] * 0.2, a[:, 1:]), 1)
        return clock, driver, a, (1 - a) * driver

    def decode(self, state):
        base = F.gelu(self.shared_head(self.head_norm(state)))
        raw = torch.cat([head(base) for head in self.heads], -1).float()
        if self.options["output"] == "softplus":
            magnitude = self.center[:3] * F.softplus(raw[..., :3] + 0.54132485)
        else:
            magnitude = self.center[:3] + self.scale[:3] * raw[..., :3]
        dvs = 2 * (raw[..., 3:] * self.scale[3] * 2 + self.options["dvs_bias"]).sigmoid()
        return torch.cat((magnitude, dvs), -1)

    @staticmethod
    def observation_age(available, days):
        known = days[..., None].masked_fill(~available, -1).cummax(1).values
        prior = torch.cat((torch.full_like(known[:, :1], -1),
                           known[:, :-1]), 1)
        seen = prior >= 0
        age = ((days[..., None] - prior).clamp_min(0).float() / 30).log1p().masked_fill(~seen, 0)
        return age, seen.float()

    def forward(self, batch, keep=None):
        selected = batch.available if keep is None else batch.available & keep
        clock, driver, a, b = self.transitions(batch)
        shape = batch.day.shape
        observed = {name: self.source[name](batch.frames[name], shape) for name in SOURCES}
        age, seen = self.observation_age(selected, batch.day)
        rates, measurements = [], []
        for i, name in enumerate(SOURCES):
            content = observed[name]
            condition = torch.cat((content, clock, age[..., i:i+1], seen[..., i:i+1]), -1)
            rate = self.gates[name](condition).float()
            valid = selected[..., i, None]
            measurement = self.target[name](content).float()
            if self.options["innovation"]:
                measurement = driver + measurement
            rates.append((rate.sigmoid() if name == "PHONE" else F.softplus(rate)).masked_fill(~valid, 0))
            measurements.append(measurement)
        remote_strength = torch.stack(rates[:-1]).sum(0)
        remote_a = (-remote_strength).exp()
        remote_b = sum(r * m for r, m in zip(rates[:-1], measurements[:-1], strict=True))
        remote_b = remote_b * (-torch.expm1(-remote_strength) / remote_strength.clamp_min(1e-10))
        phone_gate = rates[-1]
        phone_a = 1 - phone_gate
        phone_b = phone_gate * measurements[-1]
        overall_a = phone_a * remote_a * a
        overall_b = phone_a * (remote_a * b + remote_b) + phone_b
        posterior = affine_scan(overall_a, overall_b, self.initial[None].expand(shape[0], -1))
        previous = previous_states(posterior, self.initial)
        prior = a * previous + b
        after_remote = remote_a * prior + remote_b
        return FilteringOutput(posterior, self.decode(posterior), self.decode(after_remote), prior, after_remote,
                               torch.stack(rates[:-1], -1), phone_gate, observed, a, b)

    def open_loop(self, result, batch, row, start, lead):
        """Apply the same continuous process after the anchor with all writes removed."""
        cols = start[:, None] + torch.arange(1, lead + 1, device=start.device)
        bounded = cols.clamp_max(result.posterior.shape[1] - 1)
        r = row[:, None]
        valid = batch.active[r, bounded] & (cols == bounded)
        a = result.a[r, bounded].masked_fill(~valid[..., None], 1)
        b = result.b[r, bounded].masked_fill(~valid[..., None], 0)
        return affine_scan(a, b, result.posterior[row, start]), bounded, valid

    def rollouts(self, batch, keep, row, start, horizons):
        observed = self(batch, keep)
        values, _, valid = self.open_loop(observed, batch, row, start, max(horizons))
        indices = torch.as_tensor(horizons, device=row.device) - 1
        return self.decode(values[:, indices]), valid[:, indices]

    def predict(self, batch, keep=None):
        return self(batch, keep).normal_traits


class KernelPhone(SourceEncoder):
    def __init__(self, visual, width, options):
        super().__init__("PHONE",visual,width,options)
        self.embed=nn.Linear(4,width,bias=False)
        nn.init.normal_(self.embed.weight,std=0.35)
        self.magnitude=options["kernel_scale"]

    def forward(self, frame, shape):
        image=super().forward(replace(frame,values=frame.values[:,:-1]),shape)
        feature=frame.values[:,-1,:4].float()
        summary=feature.new_zeros((shape[0]*shape[1],4)).index_add(0,frame.address,feature)
        count=feature.new_zeros((shape[0]*shape[1],1)).index_add(0,frame.address,feature[:,:1]*0+1)
        pooled=(summary/count.clamp_min(1)).reshape(*shape,4)
        return image+self.embed(pooled).float()*self.magnitude


class KernelCropFilter(CropFilter):
    def __init__(self, sizes, center, scale, options):
        super().__init__(sizes,center,scale,options)
        self.source["PHONE"]=KernelPhone(sizes["PHONE"],options["embedding"],options)
        self.teacher["PHONE"]=deepcopy(self.source["PHONE"]).requires_grad_(False).eval()

def final_options():
    return json.loads(files(__package__).joinpath("options.json").read_text(encoding="utf-8"))


class StagedUpdateCropStateEstimator(KernelCropFilter):
    """Final single-state model. Supply training-only trait centers and scales in LAI, AGB, LNC, DVS order."""
    def __init__(self, input_sizes, output_center, output_scale):
        super().__init__(input_sizes, output_center, output_scale, final_options())
