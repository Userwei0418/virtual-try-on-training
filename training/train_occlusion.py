"""Train a small foreground-arm classifier on synthetic depth and pose data."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


FEATURES = ["midNear", "endNear", "overlap", "visibility", "yaw", "forearm"]


def synthetic_segments(count, seed):
    rng = np.random.default_rng(seed)
    mode = rng.integers(0, 3, count)
    near = rng.normal(np.take([-0.32, 0.05, 0.37], mode), 0.21, count)
    end_near = near + rng.normal(0.04, 0.18, count)
    overlap = rng.beta(1.35, 1.25, count)
    visibility = rng.beta(5, 1.1, count)
    yaw = rng.uniform(0, 0.8, count)
    forearm = rng.integers(0, 2, count).astype(float)
    depth_score = 0.7 * near + 0.3 * end_near
    front = depth_score > 0.035 + 0.035 * yaw + 0.035 * (1 - forearm)
    targets = front & (overlap > 0.15) & (visibility > 0.49)
    observed = np.column_stack([
        np.clip(near + rng.normal(0, 0.055, count), -1.4, 1.4),
        np.clip(end_near + rng.normal(0, 0.07, count), -1.4, 1.4),
        np.clip(overlap + rng.normal(0, 0.035, count), 0, 1),
        np.clip(visibility + rng.normal(0, 0.025, count), 0, 1),
        yaw,
        forearm,
    ])
    return torch.tensor(observed, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


torch.manual_seed(1729)
torch.set_num_threads(2)
train_x, train_y = synthetic_segments(18000, 1729)
test_x, test_y = synthetic_segments(5000, 9031)

model = nn.Sequential(nn.Linear(len(FEATURES), 10), nn.Tanh(), nn.Linear(10, 1))
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
with torch.no_grad():
    initial_loss = loss_fn(model(test_x).squeeze(-1), test_y).item()

for epoch in range(32):
    for indices in torch.randperm(len(train_x)).split(512):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(train_x[indices]).squeeze(-1), train_y[indices])
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    logits = model(test_x).squeeze(-1)
    test_loss = loss_fn(logits, test_y).item()
    prediction = logits > 0
    expected = test_y.bool()
    accuracy = (prediction == expected).float().mean().item()
    true_positive = (prediction & expected).sum().item()
    f1 = 2 * true_positive / (prediction.sum().item() + expected.sum().item())

def rounded(parameter):
    return np.round(parameter.detach().numpy().astype(float), 6).tolist()


import google.colab  # Record the runtime that produced the browser weights.

payload = {
    "schema": 1,
    "runtime": "Google Colab CPU",
    "data": "synthetic pose and depth segments",
    "trainCount": len(train_x),
    "testCount": len(test_x),
    "accuracy": round(accuracy, 4),
    "f1": round(f1, 4),
    "features": FEATURES,
    "w1": rounded(model[0].weight),
    "b1": rounded(model[0].bias),
    "w2": rounded(model[2].weight)[0],
    "b2": rounded(model[2].bias)[0],
}
export = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
Path("/content/occlusion-model.json").write_text(export + "\n", encoding="utf-8")
print(f"Colab CPU | train {len(train_x)} | held out {len(test_x)}")
print(f"Held-out synthetic accuracy {accuracy:.2%} | F1 {f1:.3f} | loss {initial_loss:.4f} -> {test_loss:.4f}")
print("MODEL_JSON=" + export)
