from dataclasses import dataclass
import torch
from torch import Tensor

SOURCES = ("S2", "LS", "S1", "STA", "PHONE")
TRAITS = ("LAI", "AGB", "LNC", "DVS")


@dataclass(frozen=True)
class TraitTargets:
    values: Tensor              # [B,T,K], physical units (DVS in [0,2])
    valid: Tensor               # [B,T,K], one mask per trait

@dataclass(frozen=True)
class Frames:
    values: torch.Tensor
    address: torch.Tensor
    view: torch.Tensor | None


@dataclass(frozen=True)
class CropBatch:
    units: tuple[str, ...]
    day: torch.Tensor
    known_dat: torch.Tensor
    active: torch.Tensor
    available: torch.Tensor
    segment: torch.Tensor
    labels: TraitTargets
    frames: dict[str, Frames]

    def clocks(self, mode, phase_scale=120.0):
        elapsed = (self.day - self.day[:, :1]).masked_fill(~self.active, 0).float()
        delta = torch.diff(self.day, prepend=self.day[:, :1], dim=1).masked_fill(~self.active, 0).float()
        phase = elapsed / phase_scale
        clock = torch.stack((phase, self.known_dat.float(), delta.log1p()), -1)
        if mode == "basis":
            knots = phase.new_tensor([0.15, 0.35, 0.55, 0.75, 0.95])
            smooth = torch.exp(-0.5 * ((phase[..., None] - knots) / 0.14).square())
            clock = torch.cat((clock, smooth), -1)
        return clock, delta
