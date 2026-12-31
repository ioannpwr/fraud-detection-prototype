from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    raw_dir: Path = Path("data/raw")
    out_dir: Path = Path("outputs")
    seed: int = 42

    train_frac: float = 0.70
    val_frac: float = 0.15

    max_missing: float = 0.99
    max_onehot: int = 12
    v_corr_threshold: float = 0.90
    corr_sample: int = 100_000
    indicator_min_missing: float = 0.01

    ae_hidden: tuple[int, ...] = (128, 64)
    ae_bottlenecks: tuple[int, ...] = (8, 16, 32)
    ae_noise_std: float = 0.1
    ae_lr: float = 1e-3
    ae_weight_decay: float = 1e-5
    ae_batch_size: int = 2048
    ae_max_epochs: int = 40
    ae_patience: int = 4
    ae_seeds: tuple[int, ...] = (42, 43, 44, 45, 46)

    if_estimators: int = 300
    if_max_samples: int = 4096

    ocsvm_sample: int = 20_000
    ocsvm_nu: float = 0.05

    lr_c: float = 0.1
    lr_max_iter: int = 300

    xgb_params: dict = field(default_factory=lambda: dict(
        n_estimators=3000,
        learning_rate=0.03,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=100,
    ))

    label_fractions: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00)
    alert_rates: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10)
    bootstrap_rounds: int = 200
    top_profile_rate: float = 0.01

    review_cost: float = 5.0
    fraud_loss_mult: float = 1.0
    block_fp_rate: float = 0.10
    review_costs_grid: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
    loss_mult_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
    block_fp_grid: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.40)
