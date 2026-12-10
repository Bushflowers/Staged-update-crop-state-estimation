"""Pack a satellite scene using training-only normalization and explicit masks."""
import json
from importlib.resources import files
import torch


def schema():
    return json.loads(files(__package__).joinpath("satellite.json").read_text(encoding="utf-8"))


def encode_scene(source, bands, conditions, settings=None):
    config = (schema() if settings is None else settings)[source]
    def columns(names, record):
        values = torch.tensor([float("nan") if record.get(key) is None else record[key] for key in names],dtype=torch.float32)
        return values, values.isfinite()
    values, valid = columns(config["bands"], bands)
    if not valid.any():
        raise ValueError("A satellite scene needs at least one valid band")
    quality, known = columns(config["condition_fields"], conditions)
    normalized = (values-torch.tensor(config["mean"])) / torch.tensor(config["std"])
    return torch.cat((normalized.masked_fill(~valid,0), valid.float(), quality.masked_fill(~known,0), known.float()))
