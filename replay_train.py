import argparse
from pathlib import Path

import duckdb
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from tqdm import tqdm
from transformers import AutoTokenizer

from data import PairBatch, TokenizedPairDataset
from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
from losses import combine_jepa_loss
from predictor import build_predictor
from query import config_from_checkpoint
from train import LanguageJEPA, load_trainable_checkpoint, save_trainable_checkpoint


def load_replay_dataset(
    source_path: Path,
    tokenizer,
    max_length: int,
    cond_max_length: int,
    mode: str = "outcome",
    only_succeeded: bool = False,
) -> TokenizedPairDataset:
    """Load high-surprise replay transitions from Parquet or DuckDB into a TokenizedPairDataset.

    Modes:
    - 'outcome': (goal, cond=action_payload) -> stdout/stderr (calibrates world-model surprise!)
    - 'action':  (goal, cond=None) -> action_payload (reinforces successful commands)
    """
    if source_path.suffix == ".parquet":
        con = duckdb.connect()
        where = "WHERE succeeded = TRUE" if only_succeeded else ""
        rows = con.execute(
            f"SELECT goal, action_payload, COALESCE(NULLIF(stdout, ''), stderr, action_payload) "
            f"FROM read_parquet('{str(source_path)}') {where}"
        ).fetchall()
        con.close()
    else:
        con = duckdb.connect(str(source_path), read_only=True)
        where = "WHERE succeeded = TRUE" if only_succeeded else ""
        rows = con.execute(
            f"SELECT goal, action_payload, COALESCE(NULLIF(stdout, ''), stderr, action_payload) "
            f"FROM transitions {where} ORDER BY surprise_l2 DESC"
        ).fetchall()
        con.close()

    if not rows:
        raise ValueError(f"No replay transitions found in {source_path}")

    xs = [str(r[0]) for r in rows]
    actions = [str(r[1]) for r in rows]
    outcomes = [str(r[2]) for r in rows]

    ys = outcomes if mode == "outcome" else actions
    x_tok = tokenizer(
        xs, padding="max_length", max_length=max_length, truncation=True, return_tensors="np"
    )
    y_tok = tokenizer(
        ys, padding="max_length", max_length=max_length, truncation=True, return_tensors="np"
    )
    c_ids = None
    c_mask = None
    if mode == "outcome":
        c_tok = tokenizer(
            actions,
            padding="max_length",
            max_length=cond_max_length,
            truncation=True,
            return_tensors="np",
        )
        c_ids = np.asarray(c_tok["input_ids"], dtype=np.int32)
        c_mask = np.asarray(c_tok["attention_mask"], dtype=np.int32)

    return TokenizedPairDataset(
        x_ids=np.asarray(x_tok["input_ids"], dtype=np.int32),
        x_mask=np.asarray(x_tok["attention_mask"], dtype=np.int32),
        y_ids=np.asarray(y_tok["input_ids"], dtype=np.int32),
        y_mask=np.asarray(y_tok["attention_mask"], dtype=np.int32),
        c_ids=c_ids,
        c_mask=c_mask,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continual LoRA + Flow replay fine-tuning from DuckDB high-surprise transitions."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_jepa_mixed_flow.pkl"),
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=Path("replay_high_surprise.parquet"),
        help="Path to exported Parquet or agent_memory.duckdb",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("checkpoints/best_jepa_replay_flow.pkl"),
    )
    parser.add_argument("--mode", choices=["outcome", "action"], default="outcome")
    parser.add_argument("--only-succeeded", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    cfg = config_from_checkpoint(args.checkpoint)
    rngs = nnx.Rngs(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)

    c_max = cfg.data.cond_max_length or 64
    replay_ds = load_replay_dataset(
        args.replay,
        tokenizer,
        max_length=cfg.max_length,
        cond_max_length=c_max,
        mode=args.mode,
        only_succeeded=args.only_succeeded,
    )
    bs = min(args.batch_size, len(replay_ds))
    print(f"Loaded {len(replay_ds)} replay transitions from {args.replay} (mode={args.mode}, B={bs})")

    backbone = load_modernbert_with_lora(cfg.encoder.preset, rank=cfg.encoder.lora_rank)
    model = LanguageJEPA(
        LanguageJEPAEncoder.from_config(cfg, backbone, rngs=rngs),
        build_predictor(cfg, rngs=rngs),
    )
    load_trainable_checkpoint(model, args.checkpoint)

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=args.lr, weight_decay=1e-2),
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    sigreg_cfg = cfg.sigreg

    @nnx.jit
    def replay_step(m, opt, step_key, batch: PairBatch):
        key_pred, key_reg = jax.random.split(step_key)

        def loss_fn(mod):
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
            return combine_jepa_loss(pred_loss, z_x, z_y, key_reg, sigreg_cfg, z_c=z_c)

        (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return metrics

    base_key = jax.random.PRNGKey(cfg.seed + 999)
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        batches = list(replay_ds.iter_batches(bs, shuffle=True, drop_last=True, seed=epoch))
        pbar = tqdm(batches, desc=f"Replay Epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        last_m = None
        for b in pbar:
            last_m = replay_step(model, optimizer, jax.random.fold_in(base_key, global_step), b)
            pbar.set_postfix(
                tot=f"{float(last_m['total']):.3f}",
                pred=f"{float(last_m['pred']):.3f}",
                reg=f"{float(last_m['sigreg']):.2f}",
            )
            global_step += 1

    save_trainable_checkpoint(model, args.out, cfg=cfg, epoch=args.epochs, metrics={"replay_steps": global_step})
    print(f"Saved replay-updated checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
