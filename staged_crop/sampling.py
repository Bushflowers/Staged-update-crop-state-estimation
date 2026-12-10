import random
from hashlib import blake2b
import torch


def stable_rng(seed, epoch, key):
    return random.Random(int.from_bytes(blake2b(f"{seed}:{epoch}:{key}".encode(), digest_size=8).digest()))


def sample_anchors(length, target, received_phone, traits, horizons, rng, count, phone_anchors=2, label_anchors=2):
    pool, trait_starts = [], []
    for i in range(length):
        future = [i + k for k in horizons if i + k < length]
        if any(target[j] for j in future):
            pool.append(i)
            if any(traits[j] for j in future):
                trait_starts.append(i)
    chosen = []

    def draw(candidates, n):
        remaining = sorted(set(candidates).difference(chosen))
        chosen.extend(rng.sample(remaining, min(n, count - len(chosen), len(remaining))))

    draw((i for i in pool if received_phone[i]), phone_anchors)
    draw(trait_starts, label_anchors)
    for third in range(3):
        draw((i for i in pool if 3 * i // length == third), 1)
    draw(pool, count)
    return chosen

class AnchorSupport:
    def training_plan(self,units,seed,epoch,options,horizons):
        keep,anchors=super().training_plan(units,seed,epoch,options,horizons)
        if epoch<=options["warm_epochs"]:
            return keep,anchors
        for i,unit in enumerate(units):
            valid_days=self.cpu["valid"][self.index[unit]].any(-1).nonzero(as_tuple=True)[0].tolist()
            rng=stable_rng(seed,epoch,unit+":labeled-forecast")
            pairs=[]
            for lead in (7,14,30):
                if lead not in horizons:
                    continue
                available=[t for t in valid_days if t>=lead]
                chosen=rng.sample(available,min(len(available),options["extra_label_anchors"]))
                anchors[i,[t-lead for t in chosen]]=True
                pairs.extend((t,lead) for t in available)
            if pairs and options["target_gap"] and rng.random()<options["target_gap"]:
                t,lead=rng.choice(pairs)
                keep[i,t-lead+1:t+1]=False
        return keep,anchors
