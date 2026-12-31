from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import Config


class Autoencoder(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...], bottleneck: int):
        super().__init__()
        dims = [n_features, *hidden, bottleneck]
        enc, dec = [], []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        rev = dims[::-1]
        for a, b in zip(rev[:-2], rev[1:-1]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        dec.append(nn.Linear(rev[-2], rev[-1]))
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


@dataclass
class TrainedAE:
    model: Autoencoder
    history: list[dict]
    bottleneck: int
    seed: int


def _batches(n: int, size: int, rng: np.random.Generator | None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def train_autoencoder(x_train: np.ndarray, x_val: np.ndarray, cfg: Config,
                      bottleneck: int, seed: int) -> TrainedAE:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Autoencoder(x_train.shape[1], cfg.ae_hidden, bottleneck)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.ae_lr, weight_decay=cfg.ae_weight_decay)
    xt, xv = torch.from_numpy(x_train), torch.from_numpy(x_val)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(cfg.ae_max_epochs):
        model.train()
        total = 0.0
        for idx in _batches(len(xt), cfg.ae_batch_size, rng):
            batch = xt[idx]
            noisy = batch + cfg.ae_noise_std * torch.randn_like(batch)
            loss = nn.functional.mse_loss(model(noisy), batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = float(reconstruction_error(model, xv).mean())
        history.append({"epoch": epoch + 1, "train_loss": total / len(xt), "val_loss": val})
        if val < best - 1e-5:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.ae_patience:
                break
    model.load_state_dict(best_state)
    return TrainedAE(model, history, bottleneck, seed)


@torch.no_grad()
def reconstruction_error(model: Autoencoder, x, per_feature: bool = False,
                         batch_size: int = 8192) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(x) if isinstance(x, np.ndarray) else x
    out = []
    for idx in _batches(len(x), batch_size, None):
        err = (model(x[idx]) - x[idx]) ** 2
        out.append(err if per_feature else err.mean(dim=1))
    return torch.cat(out).numpy()
