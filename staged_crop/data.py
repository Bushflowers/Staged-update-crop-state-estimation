from dataclasses import replace
import torch
from .schema import CropBatch, Frames, SOURCES, TraitTargets
from .sampling import AnchorSupport, sample_anchors, stable_rng



class SeasonData:
    """In-memory collection of contiguous daily sequences, padded at their right ends."""
    def __init__(self, units, tensors, banks, scales):
        self.unit_order = tuple(units)
        self.index = {unit: i for i, unit in enumerate(units)}
        if len(self.index) != len(self.unit_order):
            raise ValueError("Season identifiers must be unique")
        self.device = torch.device("cpu")
        self.cpu = tensors
        self.data = {s: banks[s]["values"] for s in SOURCES}
        self.loc = {s: (banks[s]["indices"], banks[s].get("views")) for s in SOURCES}
        self.scales = scales

    def batch(self, units):
        ids = torch.tensor([self.index[u] for u in units])
        time = int(self.cpu["active"][ids].sum(1).max())
        values = {k: x[ids, :time].to(self.device) for k, x in self.cpu.items()}
        positions = torch.full((len(self.index),), -1)
        positions[ids] = torch.arange(len(ids))
        frames = {}
        for name, (index, view) in self.loc.items():
            batch_row = positions[index[:, 0]]
            retained = (batch_row >= 0).nonzero(as_tuple=True)[0]
            address = batch_row[retained] * time + index[retained, 1]
            frames[name] = Frames(self.data[name].index_select(0, retained.to(self.device)), address.to(self.device),
                                  None if view is None else view[retained].to(self.device))
        return CropBatch(tuple(units), values["day"], values["known_dat"], values["active"],
                         values["available"], values["segment"], TraitTargets(values["labels"], values["valid"]), frames)

    def training_plan(self, units, seed, epoch, options, horizons):
        ids = [self.index[u] for u in units]
        time = int(self.cpu["active"][ids].sum(1).max())
        available = self.cpu["available"][ids, :time]
        valid = self.cpu["valid"][ids, :time]
        keep = torch.ones_like(available)
        anchors = torch.zeros_like(valid[..., 0])
        dropout = options["daily_dropout"]
        for i, unit in enumerate(units):
            rng = stable_rng(seed, epoch, unit)
            length = int(self.cpu["active"][ids[i]].sum())
            for column, prob in enumerate(dropout):
                days = available[i, :, column].nonzero(as_tuple=True)[0].tolist()
                hidden = [day for day in days if rng.random() < prob]
                if column == 4 and len(days) - len(hidden) < min(len(days), 2):
                    restore = rng.sample(hidden, min(len(days), 2) - len(days) + len(hidden))
                    hidden = sorted(set(hidden).difference(restore))
                keep[i, hidden, column] = False
            probability = options["station_gap"] if epoch > options["warm_epochs"] else 0.0
            if probability and rng.random() < probability:
                width = min(length, rng.randint(7, 30))
                first = rng.randrange(length - width + 1)
                keep[i, first:first+width, 3] = False
            if options["all_gap"] and epoch >= options["gap_from"]:
                outage_rng = stable_rng(seed, epoch, unit + ":all-gap")
                if outage_rng.random() < options["all_gap"]:
                    width = min(length, outage_rng.randint(7, 30))
                    first = outage_rng.randrange(length - width + 1)
                    keep[i, first:first+width] = False
            if horizons:
                traits = valid[i, :length].any(-1)
                remote = available[i, :length, :4].any(-1)
                phone = available[i, :length, 4] & keep[i, :length, 4]
                idx = sample_anchors(length, (traits | remote).tolist(), phone.tolist(), traits.tolist(),
                                     horizons, rng, options["anchors"], 2, 2)
                anchors[i, idx] = True
        return keep.to(self.device), anchors.to(self.device)


class ModelData(AnchorSupport, SeasonData):
    """Daily inputs with a four-trait phone feature at each phone event."""
    def __init__(self, units, tensors, banks, scales, phone_features):
        super().__init__(units, tensors, banks, scales)
        self.extra = phone_features
        if phone_features.shape != (*tensors["day"].shape, 4):
            raise ValueError("Expected phone features of shape [season, day, 4]")

    def batch(self, units):
        batch=super().batch(units)
        phone=batch.frames["PHONE"]
        rows=torch.as_tensor([self.index[u] for u in units],device=self.device)
        width=batch.day.shape[1]
        row=phone.address//width
        day=phone.address%width
        additions=phone.values.new_zeros((len(row),1,phone.values.shape[-1]))
        additions[:,0,:4]=self.extra[rows[row],day].to(additions.dtype)
        images=replace(phone,values=torch.cat((phone.values,additions),1))
        return replace(batch,frames=batch.frames|{"PHONE":images})
