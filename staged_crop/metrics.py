"""Validation and test metrics in physical units with explicit missing-label masks."""

import torch


class ValidationMetrics:
    def __init__(self, names, scales):
        self.names = names
        self.scales = scales
        self.sums = torch.zeros((len(names), 5), dtype=torch.float64)
        self.macro = [[] for _ in names]

    @staticmethod
    def report(stats):
        n, se, ae, sy, sy2 = map(float, stats)
        if not n:
            return {"n": 0, "rmse": None, "mae": None, "r2": None}
        ss = sy2 - sy * sy / n
        return {"n": int(n), "rmse": (se / n) ** 0.5, "mae": ae / n,
                "r2": 1 - se / ss if n > 1 and ss > 1e-12 else None}

    def add(self, prediction, targets, records):
        true = targets.values.double().masked_fill(~targets.valid, 0)
        pred = prediction.double().masked_fill(~targets.valid, 0)
        error = pred - true
        stats = torch.stack((targets.valid.sum(1), error.square().sum(1), error.abs().sum(1),
                             true.sum(1), true.square().sum(1)), dim=-1).cpu()
        if not bool(torch.isfinite(stats).all()):
            raise FloatingPointError(f"Nonfinite validation output in {list(records)}")
        self.sums += stats.sum(0)
        for row in stats:
            for i, trait in enumerate(row):
                if trait[0]:
                    self.macro[i].append(self.report(trait))

    def finish(self):
        out = {}
        normalized = []
        for i, name in enumerate(self.names):
            global_metrics = self.report(self.sums[i])
            parts = self.macro[i]
            macro = {"seasons": len(parts)}
            for metric in ("rmse", "mae", "r2"):
                known = [s[metric] for s in parts if s[metric] is not None]
                macro[metric] = sum(known) / len(known) if known else None
            scale = self.scales[name]
            if scale and global_metrics["rmse"] is not None:
                normalized.append(global_metrics["rmse"] / scale)
            out[name] = global_metrics | {"season_macro": macro, "selection_std": scale}
        return {"score": sum(normalized) / len(normalized) if normalized else None,
                "score_traits": len(normalized), "traits": out}
