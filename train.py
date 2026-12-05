import argparse
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax
from flax import nnx
from tqdm import tqdm
from transformers import AutoTokenizer

from config import (
    DATASET_PRESETS,
    JEPAConfig,
    apply_dataset_preset,
    apply_scale_preset,
    scale_mix_slots,
)
from data import MixedPairDataset, PairBatch, load_pair_dataset
from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
from eval import evaluate_frozen_baseline, evaluate_jepa
from losses import combine_jepa_loss
from predictor import build_predictor


class LanguageJEPA(nnx.Module):
    """Joint Language JEPA container holding shared encoder and predictor."""

    def __init__(self, encoder: LanguageJEPAEncoder, predictor: nnx.Module):
        self.encoder = encoder
        self.predictor = predictor


def save_trainable_checkpoint(
    model: LanguageJEPA,
    path: Path,
    *,
    cfg: JEPAConfig | None = None,
    epoch: int | None = None,
    metrics: dict[str, float] | None = None,
) -> None:
    """Save trainable nnx.Param tensors (LoRA + projector + predictor) with metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pure = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    payload = {
        "config": asdict(cfg) if cfg is not None else None,
        "epoch": epoch,
        "metrics": metrics,
        "params": jax.tree.map(np.asarray, pure),
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_trainable_checkpoint(model: LanguageJEPA, path: Path) -> dict | None:
    """Restore trainable nnx.Param tensors (supports both new metadata and legacy format)."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict) and "params" in payload and "config" in payload:
        pure_np = payload["params"]
        meta = {k: v for k, v in payload.items() if k != "params"}
    else:
        pure_np = payload
        meta = None
    state = nnx.state(model, nnx.Param)
    nnx.replace_by_pure_dict(state, jax.tree.map(jnp.asarray, pure_np))
    nnx.update(model, state)
    return meta


def format_eval_line(tag: str, metrics: dict[str, float]) -> str:
    return (
        f"[{tag}] "
        f"mse={metrics['val_pred_mse']:.4f} | "
        f"L2 R@1={metrics['l2_R@1']*100:.2f}% R@5={metrics['l2_R@5']*100:.2f}% | "
        f"Cos R@1={metrics['cos_R@1']*100:.2f}% R@5={metrics['cos_R@5']*100:.2f}% | "
        f"eRank(x/y)={metrics['zx_erank']:.1f}/{metrics['zy_erank']:.1f} | "
        f"std(x/y)={metrics['zx_std']:.2f}/{metrics['zy_std']:.2f}"
    )


def train(
    cfg: JEPAConfig,
    max_steps_per_epoch: int | None = None,
    resume_from: Path | None = None,
) -> None:
    rngs = nnx.Rngs(cfg.seed)
    base_key = jax.random.PRNGKey(cfg.seed)

    # 1. Load tokenizer and dataset(s)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)
    is_mixed = cfg.data.mix_slots is not None

    if is_mixed:
        assert cfg.data.mix_slots is not None
        slots = scale_mix_slots(cfg.data.mix_slots, cfg.data.batch_size)
        cfg.data.mix_slots = slots
        train_splits = {}
        val_splits = {}
        for sub_name in slots:
            sub_cfg = apply_dataset_preset(JEPAConfig(), sub_name)
            sub_cfg.max_length = cfg.max_length
            if sub_cfg.data.cond_field is not None:
                sub_cfg.data.cond_max_length = cfg.data.cond_max_length
            train_splits[sub_name] = load_pair_dataset(
                sub_cfg, tokenizer, sub_cfg.data.train_split, is_train=True
            )
            val_splits[sub_name] = load_pair_dataset(
                sub_cfg, tokenizer, sub_cfg.data.val_split, is_train=False
            )
        mixed_train_ds = MixedPairDataset(train_splits, slots)
        steps_per_epoch = cfg.data.steps_per_epoch or 500
        if max_steps_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
        print(
            f"Mixed Dataset: {slots} (B={mixed_train_ds.batch_size}, "
            f"B_cond={mixed_train_ds.cond_batch_size}, L={cfg.max_length}, "
            f"L_cond={cfg.data.cond_max_length})"
        )
    else:
        train_ds = load_pair_dataset(cfg, tokenizer, cfg.data.train_split, is_train=True)
        val_splits = {
            cfg.data.name: load_pair_dataset(cfg, tokenizer, cfg.data.val_split, is_train=False)
        }
        steps_per_epoch = len(train_ds) // cfg.data.batch_size
        if max_steps_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
        print(
            f"Dataset: {cfg.data.dataset_name} "
            f"(train={len(train_ds)}, val={len(val_splits[cfg.data.name])}, "
            f"L={cfg.max_length}, B={cfg.data.batch_size})"
        )

    total_steps = max(1, steps_per_epoch * cfg.train.num_epochs)
    warmup_steps = max(1, int(total_steps * cfg.train.warmup_fraction))
    print(
        f"Schedule: {cfg.train.num_epochs} epochs x {steps_per_epoch} steps = "
        f"{total_steps} steps (warmup={warmup_steps})"
    )

    # 2. Initialize encoder, predictor, and optimizer
    backbone = load_modernbert_with_lora(
        preset=cfg.encoder.preset,
        rank=cfg.encoder.lora_rank,
    )
    encoder = LanguageJEPAEncoder.from_config(cfg, backbone, rngs=rngs)
    predictor = build_predictor(cfg, rngs=rngs)
    model = LanguageJEPA(encoder, predictor)
    if resume_from is not None:
        meta = load_trainable_checkpoint(model, resume_from)
        prev_ep = meta.get("epoch") if isinstance(meta, dict) else None
        print(f"Resumed trainable weights from {resume_from} (prev_epoch={prev_ep})", flush=True)

    n_trainable = sum(
        x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param))
    )
    print(
        f"Predictor: {cfg.predictor.kind} (stop_grad_target={cfg.sigreg.stop_grad_target}) | "
        f"Trainable params (LoRA + projector + predictor): {n_trainable:,}"
    )

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=cfg.train.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max(total_steps, warmup_steps + 1),
        end_value=cfg.train.learning_rate * 0.05,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.train.max_grad_norm),
        optax.adamw(
            learning_rate=lr_schedule,
            weight_decay=cfg.train.weight_decay,
        ),
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # 2b. Optional multi-device SPMD data parallelism (e.g. 4x TPU v6e Pod)
    devices = jax.devices()
    n_devices = len(devices)
    data_sharding = None
    replicated_sharding = None
    if n_devices > 1:
        if cfg.data.batch_size % n_devices != 0:
            raise ValueError(
                f"Global batch_size={cfg.data.batch_size} must be divisible by n_devices={n_devices}"
            )
        if is_mixed and mixed_train_ds.cond_batch_size % n_devices != 0:
            raise ValueError(
                f"Mixed cond_batch_size={mixed_train_ds.cond_batch_size} must be divisible by n_devices={n_devices}"
            )
        mesh = Mesh(np.array(devices), ("data",))
        replicated_sharding = NamedSharding(mesh, P())
        data_sharding = NamedSharding(mesh, P("data"))
        # Replicate all model params, frozen backbone vars, and optimizer state across devices
        graph_state = nnx.state((model, optimizer))
        graph_state = jax.device_put(graph_state, replicated_sharding)
        nnx.update((model, optimizer), graph_state)
        print(
            f"SPMD Data Parallelism enabled: {n_devices} devices ({devices[0].platform}) | "
            f"global B={cfg.data.batch_size} ({cfg.data.batch_size // n_devices}/device)",
            flush=True,
        )

    def _shard_batch(b: PairBatch) -> PairBatch:
        if data_sharding is None:
            return b
        return jax.tree.map(
            lambda x: jax.device_put(x, data_sharding) if x is not None else None,
            b,
        )

    # 3. JIT-compiled training step (compiled once for all epochs)
    sigreg_cfg = cfg.sigreg

    @nnx.jit
    def train_step(
        m: LanguageJEPA,
        opt: nnx.Optimizer,
        step_key: jax.Array,
        batch: PairBatch,
    ) -> dict[str, jax.Array]:
        key_pred, key_reg = jax.random.split(step_key)

        def loss_fn(mod: LanguageJEPA):
            z_x = mod.encoder(batch.x_ids, batch.x_mask, training=False)
            z_y = mod.encoder(batch.y_ids, batch.y_mask, training=False)
            z_c = (
                mod.encoder(batch.c_ids, batch.c_mask, training=False)
                if batch.c_ids is not None and batch.c_mask is not None
                else None
            )
            pred_loss = mod.predictor.loss(
                z_x,
                z_y,
                key_pred,
                cond=z_c,
                stop_grad_target=sigreg_cfg.stop_grad_target,
            )
            return combine_jepa_loss(
                pred_loss, z_x, z_y, key_reg, sigreg_cfg, z_c=z_c
            )

        (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return metrics

    # 4. Step-0 baseline and untrained evaluation across all validation splits
    def run_all_evals(tag: str) -> tuple[float, dict[str, dict[str, float]]]:
        all_metrics = {}
        for split_name, ds in val_splits.items():
            m = evaluate_jepa(
                model.encoder,
                model.predictor,
                ds,
                batch_size=cfg.data.batch_size,
                data_sharding=data_sharding,
            )
            all_metrics[split_name] = m
            label = f"{tag} | {split_name}" if is_mixed else tag
            print(format_eval_line(label, m), flush=True)
        mean_r5 = float(np.mean([m["l2_R@5"] for m in all_metrics.values()]))
        return mean_r5, all_metrics

    for split_name, ds in val_splits.items():
        base_metrics = evaluate_frozen_baseline(
            model.encoder,
            ds,
            batch_size=cfg.data.batch_size,
            data_sharding=data_sharding,
        )
        prefix = f"Frozen ModernBERT | {split_name}" if is_mixed else "Frozen ModernBERT"
        print(
            f"[{prefix}] "
            f"Cos R@1={base_metrics['baseline_cos_R@1']*100:.2f}% "
            f"R@5={base_metrics['baseline_cos_R@5']*100:.2f}% | "
            f"eRank(x/y)={base_metrics['baseline_hx_erank']:.1f}/{base_metrics['baseline_hy_erank']:.1f}"
        )

    best_r5, _ = run_all_evals("Step 0")

    # 5. Main training loop
    ckpt_name = f"best_jepa_{cfg.data.name}_{cfg.predictor.kind}.pkl"
    ckpt_path = Path(cfg.train.checkpoint_dir) / ckpt_name
    global_step = 0

    for epoch in range(1, cfg.train.num_epochs + 1):
        if is_mixed:
            batch_iter = mixed_train_ds.iter_batches(
                steps_per_epoch=steps_per_epoch,
                seed=cfg.seed + epoch,
            )
        else:
            batch_iter = train_ds.iter_batches(
                batch_size=cfg.data.batch_size,
                shuffle=True,
                drop_last=True,
                seed=cfg.seed + epoch,
            )
        use_tqdm = sys.stderr.isatty()
        pbar = tqdm(
            batch_iter,
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{cfg.train.num_epochs}",
            dynamic_ncols=True,
            disable=not use_tqdm,
        )
        post_compile_t0: float | None = None
        log_interval = max(1, cfg.train.log_every * 5)

        for step_in_epoch, batch in enumerate(pbar, start=1):
            step_key = jax.random.fold_in(base_key, global_step)
            if replicated_sharding is not None:
                step_key = jax.device_put(step_key, replicated_sharding)
            metrics = train_step(model, optimizer, step_key, _shard_batch(batch))

            if step_in_epoch == 1:
                # Block on step 1 so XLA compile finishes before starting throughput timer
                _ = float(metrics["total"])
                post_compile_t0 = time.perf_counter()

            if (
                step_in_epoch == 1
                or step_in_epoch % cfg.train.log_every == 0
                or step_in_epoch == steps_per_epoch
            ):
                lr_now = float(lr_schedule(global_step))
                tot_val = float(metrics["total"])
                pred_val = float(metrics["pred"])
                reg_val = float(metrics["sigreg"])
                if use_tqdm:
                    pbar.set_postfix(
                        tot=f"{tot_val:.3f}",
                        pred=f"{pred_val:.3f}",
                        reg=f"{reg_val:.2f}",
                        lr=f"{lr_now:.1e}",
                    )
                elif (
                    step_in_epoch == 1
                    or step_in_epoch % log_interval == 0
                    or step_in_epoch == steps_per_epoch
                ):
                    eta_str = ""
                    if step_in_epoch > 1 and post_compile_t0 is not None:
                        elapsed = time.perf_counter() - post_compile_t0
                        sec_per_it = elapsed / (step_in_epoch - 1)
                        rem_min = sec_per_it * (steps_per_epoch - step_in_epoch) / 60.0
                        eta_str = f" | {sec_per_it:.2f}s/it | ETA {rem_min:.1f}m"
                    print(
                        f"[Epoch {epoch}/{cfg.train.num_epochs} | step {step_in_epoch}/{steps_per_epoch}] "
                        f"tot={tot_val:.3f} pred={pred_val:.3f} reg={reg_val:.2f} lr={lr_now:.1e}{eta_str}",
                        flush=True,
                    )
            global_step += 1

            if max_steps_per_epoch is not None and step_in_epoch >= max_steps_per_epoch:
                break

        if epoch % cfg.train.eval_every_epochs == 0 or epoch == cfg.train.num_epochs:
            mean_r5, val_all = run_all_evals(f"Epoch {epoch}")
            if cfg.train.save_best and mean_r5 > best_r5:
                best_r5 = mean_r5
                save_trainable_checkpoint(
                    model,
                    ckpt_path,
                    cfg=cfg,
                    epoch=epoch,
                    metrics=val_all if is_mixed else val_all[cfg.data.name],
                )
                print(
                    f"  * saved {ckpt_path} (mean L2 R@5={mean_r5*100:.2f}%)",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Language JEPA with SIGReg.")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=sorted(DATASET_PRESETS),
        default=None,
        help="Dataset preset from config.DATASET_PRESETS",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--max-length", type=int, default=None, help="Override max_length")
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Override steps_per_epoch (mixed)")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate")
    parser.add_argument("--resume", type=Path, default=None, help="Resume trainable weights from checkpoint")
    parser.add_argument(
        "--predictor",
        type=str,
        choices=["mlp", "flow"],
        default=None,
        help="Predictor architecture: 'mlp' (Phase 1) or 'flow' (Phase 2 AdaLN-MLP CFM)",
    )
    parser.add_argument(
        "--scale",
        type=str,
        choices=["local", "a100", "v6e-4"],
        default="local",
        help="Hardware scale preset ('local' = 8 GB GPU, 'a100' = 40/80 GB GPU, 'v6e-4' = 4x TPU v6e)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch, 3-step smoke test + eval",
    )
    args = parser.parse_args()

    cfg = JEPAConfig()
    if args.dataset is not None:
        apply_dataset_preset(cfg, args.dataset)
    if args.scale != "local":
        apply_scale_preset(cfg, args.scale)
    if args.epochs is not None:
        cfg.train.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.max_length is not None:
        cfg.max_length = args.max_length
    if args.steps_per_epoch is not None:
        cfg.data.steps_per_epoch = args.steps_per_epoch
    if args.lr is not None:
        cfg.train.learning_rate = args.lr
    if args.predictor is not None:
        cfg.predictor.kind = args.predictor
        if args.predictor == "flow":
            cfg.sigreg.stop_grad_target = True

    if args.smoke_test:
        cfg.train.num_epochs = 1
        cfg.train.save_best = False
        train(cfg, max_steps_per_epoch=3, resume_from=args.resume)
    else:
        train(cfg, resume_from=args.resume)
