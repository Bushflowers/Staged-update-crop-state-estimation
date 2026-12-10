"""Inspect one field visit or run it through the image backbone and crop model."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from staged_crop.data import ModelData
from staged_crop.model import StagedUpdateCropStateEstimator
from staged_crop.satellite import encode_scene, schema
from staged_crop.schema import SOURCES, TRAITS


EXAMPLES = Path(__file__).resolve().parent / "examples"


def image_path(entry):
    path = EXAMPLES / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Image checksum differs for {entry['file']}")
    return path


def example_batch(record, backbone, phone_features):
    from torchvision.io import ImageReadMode, decode_image
    from staged_crop.vision import extract_descriptors

    last = record["elapsed_day"]
    length = last + 1
    widths = {s: 2 * (len(c["bands"]) + len(c["condition_fields"])) for s, c in schema().items()}
    widths.update(STA=768, PHONE=768)
    available = torch.zeros(1, length, len(SOURCES), dtype=torch.bool)
    banks = {}
    for col, source in enumerate(SOURCES):
        if source in ("STA", "PHONE"):
            entries = record["station_images" if source == "STA" else "phone_images"]
            # A source may have several images on the same date.
            frames = [decode_image(str(image_path(entry)), mode=ImageReadMode.RGB) for entry in entries]
            if all(frame.shape == frames[0].shape for frame in frames):
                values = extract_descriptors(backbone, torch.stack(frames), source)
            else:
                values = torch.cat([extract_descriptors(backbone, frame[None], source) for frame in frames])
        else:
            scenes = [r for r in record["satellite_scenes"] if r["source"] == source]
            values = (torch.stack([encode_scene(source, r["bands"], r["conditions"]) for r in scenes])
                      if scenes else torch.empty(0, widths[source]))
        days = ([last] * len(values) if source in ("STA", "PHONE") else [r["elapsed_day"] for r in scenes])
        indices = torch.tensor([[0, day] for day in days], dtype=torch.long).reshape(-1, 2)
        available[0, days, col] = True
        banks[source] = {"values": values, "indices": indices}
    banks["PHONE"]["views"] = torch.tensor([r["view_id"] for r in record["phone_images"]])
    labels = torch.full((1, length, 4), float("nan"))
    for i, trait in enumerate(TRAITS):
        value = record["observed_traits"][trait]
        if value is not None:
            labels[0, last, i] = value
    tensors = dict(day=torch.arange(length)[None], known_dat=torch.full((1, length), record["transplant_date_known"]),
                   active=torch.ones(1, length, dtype=torch.bool), available=available,
                   segment=torch.zeros(1, length, dtype=torch.long), labels=labels, valid=labels.isfinite())
    phone = torch.zeros(1, length, 4)
    phone[0, last] = torch.tensor(phone_features)
    data = ModelData([record["record_id"]], tensors, banks, dict.fromkeys(TRAITS, 1.0), phone)
    return data.batch([record["record_id"]]), widths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, help="Local DINOv3 ViT-B/16 backbone checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Image extraction device")
    parser.add_argument("--phone-features", nargs=4, type=float, metavar=("LAI","AGB","LNC","DVS"),
                        help="Standardized phone kernel features obtained from a training-only grouped fit")
    args = parser.parse_args()
    record = json.loads((EXAMPLES / "observation.json").read_text(encoding="utf-8"))
    for entry in record["station_images"] + record["phone_images"]:
        image_path(entry)
    sensors = [(s["source"], s["elapsed_day"]) for s in record["satellite_scenes"]]
    print(record["record_id"], "season day", record["elapsed_day"], record["observed_traits"])
    print("Station images:", len(record["station_images"]), "Phone images:", len(record["phone_images"]),
          "Satellite scenes (source, season day):", sensors)
    if args.backbone is None:
        return
    if args.phone_features is None:
        print("Image demo: using a zero auxiliary phone vector; pass --phone-features for a fitted kernel input.")
    from staged_crop.vision import FrozenDINOv3, VisionConfig
    torch.set_num_threads(4)
    backbone = FrozenDINOv3(VisionConfig(weights_path=str(args.backbone.resolve()))).to(args.device).eval()
    torch.manual_seed(42)
    with torch.inference_mode():
        batch, sizes = example_batch(record, backbone, args.phone_features or [0.0] * 4)
        model = StagedUpdateCropStateEstimator(sizes, torch.ones(4), torch.ones(4)).eval()
        stages = model(batch)
        for name, output in (("propagated", model.decode(stages.prior)), ("after routine observations", stages.pre_phone),
                             ("after phone", stages.normal_traits)):
            if not torch.isfinite(output).all():
                raise ValueError("Non-finite stage output")
            print(name, dict(zip(TRAITS, output[0,-1].tolist())))
    print("Illustrative outputs from a randomly initialized crop model and unit output scales.")


if __name__ == "__main__":
    main()
