"""Measure and constrain the shortcut response of a frozen encoder's head update."""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def digits():
    with urllib.request.urlopen(URL, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected UCI archive checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for split, count in [("tra", 3823), ("tes", 1797)]:
            rows = np.loadtxt(archive.open("optdigits." + split), delimiter=",")
            if rows.shape != (count, 65):
                raise ValueError(f"Unexpected {split} shape: {rows.shape}")
            yield torch.tensor(rows[:, :-1]).float() / 16, torch.tensor(rows[:, -1]).long()


def repair(update, midpoint, difference, budget=0.05):
    """Minimize midpoint distortion plus ridge under an RMS logit-gap budget."""
    if not np.isfinite(budget) or budget <= 0 or not len(midpoint):
        raise ValueError("Expected positive finite budget and nonempty pairs")
    if midpoint.shape != difference.shape or update.shape != (midpoint.size(1),):
        raise ValueError("Incompatible pair and update shapes")
    if not all(torch.isfinite(x).all() for x in (update, midpoint, difference)):
        raise ValueError("Nonfinite features or update")
    n, width = midpoint.shape
    metric = midpoint.T @ midpoint / n + 0.001 * torch.eye(width, dtype=update.dtype, device=update.device)
    penalty = difference.T @ difference / n
    rhs = metric @ update

    def feasible(v):
        return (difference @ v).square().mean() <= budget**2

    if feasible(update):
        return update
    lo, hi = 0.0, 1.0
    for _ in range(60):
        candidate = torch.linalg.solve(metric + hi * penalty, rhs)
        if feasible(candidate):
            break
        hi *= 2
    else:
        raise ArithmeticError("Could not bracket feasible update")
    for _ in range(40):
        scale = (lo + hi) / 2
        v = torch.linalg.solve(metric + scale * penalty, rhs)
        if feasible(v):
            hi, candidate = scale, v
        else:
            lo = scale
    return candidate


def pair(x):
    blank = torch.zeros_like(x)
    return torch.stack([torch.cat([x, blank], 1), torch.cat([blank, x], 1)])


def features(train, test, color_task):
    x, digit = train
    encoder = nn.Sequential(nn.Linear(128, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU())
    model = nn.Sequential(encoder, nn.Linear(48, 20 if color_task == "local" else 12))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    images = pair(x).flatten(0, 1)
    labels = digit.repeat(2)
    for _ in range(15):
        for idx in torch.randperm(len(images)).split(256):
            logits = model(images[idx])
            loss = F.cross_entropy(logits[:, :10], labels[idx])
            if color_task != "none":
                aux = idx // len(x)
                if color_task == "local":
                    aux = aux + 2 * (labels[idx] // 2)
                loss = loss + F.cross_entropy(logits[:, 10:], aux)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        a, b = encoder(pair(x)), encoder(pair(test[0]))
        mean, std = a.mean((0, 1)), a.std((0, 1)).clamp_min(0.1)
        return [F.pad((z - mean) / std, (0, 1), value=1).double() for z in (a, b)]


def fit(start, x, y):
    w = start.clone().requires_grad_()
    for _ in range(100):
        loss = F.binary_cross_entropy_with_logits(x @ w, y.double())
        grad, = torch.autograd.grad(loss, w)
        w = (w - 0.1 * grad).detach().requires_grad_()
    return w.detach()


def select(pred, request_labels):
    """Rank binary heads by paired accuracy, querying only informative examples."""
    if pred.ndim != 3 or pred.dtype != torch.bool or 0 in pred.shape:
        raise ValueError("Expected nonempty boolean predictions [heads, views, examples]")
    counts = pred.long().sum(1)
    query = (counts != counts[0]).any(0)
    if not query.any():
        return 0, 0
    labels = request_labels(query)
    if labels.shape != (int(query.sum()),) or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected one binary label per queried example")
    gain = (counts[:, query] - counts[0, query]) @ (2 * labels.long() - 1)
    return int(gain.argmax()), int(query.sum())


def score(z, digits_test, w, base):
    labels = digits_test % 2
    pred = z @ w >= 0
    correct = pred == labels
    groups = [row[labels == k].double().mean() for row in correct for k in (0, 1)]
    cells = [row[digits_test == k].double().mean() for row in correct for k in range(6, 10)]
    gap = (z[1] - z[0]) @ (w - base)
    return dict(accuracy=correct.double().mean().item(), worst=min(groups).item(), worst_cell=min(cells).item(),
                flips=(pred[0] != pred[1]).double().mean().item(),
                update_rms=gap.square().mean().sqrt().item())


def run(seed, train, test, color_task):
    torch.manual_seed(seed)
    a, b = features(train, test, color_task)
    source = train[1] < 6
    target = torch.where(~source)[0]
    cal, audit, adapt = target[torch.randperm(len(target))].split([128, 128, len(target) - 256])
    y = train[1] % 2
    zero = a.new_zeros(a.size(-1))
    base = fit(zero, a[:, source].flatten(0, 1), y[source].repeat(2))
    mid, diff = a[:, cal].mean(0), a[1, cal] - a[0, cal]
    direction = diff.mean(0)
    basis = torch.linalg.svd(diff, full_matrices=False).Vh[:2]
    test_mask = test[1] >= 6
    z = b[:, test_mask]
    probe = fit(zero, a[:, cal].flatten(0, 1), torch.arange(2).repeat_interleave(len(cal)))
    color_acc = ((z @ probe >= 0) == torch.arange(2)[:, None]).double().mean().item()
    oracle = fit(base, a[:, adapt].flatten(0, 1), y[adapt].repeat(2))
    rows = []
    noise = torch.rand(len(adapt))
    for corr in (0.5, 0.9, 0.99):
        colors = y[adapt] ^ (noise > corr).long()
        if color_task == "local":
            colors = colors ^ (train[1][adapt] >= 8).long()
        raw = fit(base, a[colors, adapt], y[adapt])
        u = raw - base
        fixed = repair(u, mid, diff)
        scale = 0.05 / max(0.05, (diff @ u).square().mean().sqrt().item())
        budget = 0.2 * (mid @ raw).square().mean().sqrt().item()
        guarded = repair(raw, mid, diff, budget)
        heads = {
            "frozen": base, "raw": raw, "mean_projection": raw - direction * (direction @ u) / direction.square().sum(),
            "scaled": base + scale * u, "strict": base + fixed, "paired_retrain": oracle,
            "guarded": guarded,
            "top_two": raw - basis.T @ (basis @ raw),
            "head_projection": raw - direction * (direction @ raw) / direction.square().sum(),
        }
        choices = ["raw", "top_two", "guarded", "head_projection"]
        pred = (a[:, audit] @ torch.stack([heads[k] for k in choices]).T >= 0).permute(2, 0, 1)
        winner, cost = select(pred, lambda mask: y[audit[mask]])
        full = (pred == y[audit]).sum((1, 2)).argmax()
        if winner != int(full):
            raise AssertionError("Selective audit disagrees with full audit")
        random_idx = torch.randperm(len(audit))[:cost]
        random_best = (pred[:, :, random_idx] == y[audit[random_idx]]).sum((1, 2)).argmax()
        heads["selective"] = heads[choices[winner]]
        heads["random"] = heads[choices[int(random_best)]]
        for method, w in heads.items():
            audit_info = {}
            if method in ("selective", "random"):
                idx = winner if method == "selective" else int(random_best)
                audit_info = dict(queries=cost, picked=choices[idx], matches_full=idx == int(full))
            rows.append(dict(seed=seed, color_task=color_task, correlation=corr, method=method, color_probe=color_acc, **audit_info,
                             changed=not torch.equal(raw, w),
                             **score(z, test[1][test_mask], w, base)))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, test = digits()
    rows = [row for color_task in ("none", "global", "local") for seed in range(10, 30)
            for row in run(seed, train, test, color_task)]
    Path(__file__).with_name("results.json").write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    print("color_task correlation method accuracy worst_cell flips update_rms color_probe changed")
    for key in dict.fromkeys((r["color_task"], r["correlation"], r["method"]) for r in rows):
        subset = [r for r in rows if (r["color_task"], r["correlation"], r["method"]) == key]
        print(*key, *(round(np.mean([r[k] for r in subset]).item(), 4)
                      for k in ("accuracy", "worst_cell", "flips", "update_rms", "color_probe", "changed")))
