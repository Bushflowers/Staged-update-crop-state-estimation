from itertools import product
import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import GroupKFold
from torch.nn.functional import normalize

CONFIGS = tuple(product((2.5,5.0),(.04,.10,.22),(.75,1.5)))


def kernel(train, test, bias):
    # A fixed RBF + linear feature kernel on row-normalized descriptors.
    scale=np.linalg.norm(train,axis=1,keepdims=True).clip(1e-8)
    train=train/scale
    test=test/np.linalg.norm(test,axis=1,keepdims=True).clip(1e-8)
    dot=(test@train.T).clip(-1,1)
    return 0.6*dot+0.4*np.exp(-bias*(1-dot))


def ridge_predict(known,cross,y,regularizer):
    output = []
    for i in range(y.shape[1]):
        available=np.isfinite(y[:,i])
        data=y[available,i]
        prior=data.mean()
        cov=known[np.ix_(available,available)]+np.eye(len(data))*regularizer
        output.append(prior+cross[:,available]@solve(cov,data-prior,assume_a="pos",check_finite=False))
    return np.column_stack(output)

def events(data):
    coords, groups, features, targets = [], [], [], []
    for i, unit in enumerate(data.unit_order):
        batch = data.batch([unit])
        clock,_=batch.clocks("basis")
        frame=batch.frames["PHONE"]
        for day in frame.address.unique(sorted=True).tolist():
            one=normalize(frame.values[frame.address==day].float(),dim=-1)
            samples=normalize(one[:,0].mean(0),dim=0)
            patch=normalize(one[:,1:6].mean(0).flatten(),dim=0)
            features.append((clock[0,day].numpy(),samples.numpy(),patch.numpy()))
            coords.append((i,day))
            groups.append(unit)
            targets.append(batch.labels.values[0,day].numpy())
    return tuple(np.stack([r[i] for r in features]).astype(np.float64) for i in range(3)),np.array(targets),coords,groups


def compare(x, y, gamma, w):
    clock=np.exp(-2*np.square(x[0][:,None]-y[0][None,:]).sum(-1))
    return (clock + w*(kernel(y[1],x[1],gamma)+kernel(y[2],x[2],gamma))*.5)/(1+w)


def choose(x, y, group, eligible, n_folds):
    grouped = GroupKFold(n_splits=n_folds)
    splits = tuple((eligible[a],eligible[b]) for a,b in grouped.split(eligible,groups=group[eligible]))
    trials=[]
    for gamma,alpha,w in CONFIGS:
        matrix=compare(x,x,gamma,w)
        score=[]
        for a,b in splits:
            answer=ridge_predict(matrix[np.ix_(a,a)],matrix[np.ix_(b,a)],y[a],alpha)
            score.append(np.nanmean(np.sqrt(np.nanmean(np.square(answer-y[b]),axis=0))/np.nanstd(y[a],axis=0)))
        trials.append((float(np.mean(score)),gamma,alpha,w))
    return min(trials),trials


def predict(x_train, y, x_eval, best):
    _,gamma,alpha,w=best
    gram=compare(x_train,x_train,gamma,w)
    return ridge_predict(gram,compare(x_eval,x_train,gamma,w),y,alpha)


def select(x, keys):
    return tuple(a[keys] for a in x)
def fit_grouped(descriptors, targets, groups, trait_scales):
    """Fit on training events only. Returns standardized OOF features and a reusable reference."""
    groups = np.asarray(groups)
    indices = np.arange(len(groups))
    result = np.empty_like(targets, dtype=np.float64)
    for train, held in GroupKFold(5).split(indices, groups=groups):
        best, _ = choose(descriptors, targets, groups, train, 4)
        result[held] = predict(select(descriptors, train), targets[train], select(descriptors, held), best)
    best, _ = choose(descriptors, targets, groups, indices, 5)
    center = np.nanmean(targets, axis=0)
    scale = np.asarray(trait_scales)
    reference = (descriptors, targets, best, center, scale)
    return np.clip((result-center)/scale, -5, 5), reference


def apply_reference(reference, descriptors):
    train, targets, best, center, scale = reference
    return np.clip((predict(train, targets, descriptors, best)-center)/scale, -5, 5)
