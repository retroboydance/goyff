import argparse
import gc
from dataclasses import asdict
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
from datasets import load_dataset
from flax import nnx
from tqdm import tqdm
from transformers import AutoTokenizer

from config import JEPAConfig, apply_dataset_preset, apply_scale_preset
from data import _extract_raw_columns
from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
from eval import _pad_to_batch_size
from predictor import build_predictor
from query import config_from_checkpoint, encode_text_list
from soft_prompt import FrozenCausalLMBridge
from train import LanguageJEPA, load_trainable_checkpoint


def save_adapter_checkpoint(
    bridge: FrozenCausalLMBridge,
    path: Path,
    *,
    cfg: JEPAConfig,
    epoch: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pure = nnx.to_pure_dict(nnx.state(bridge.adapter, nnx.Param))
    payload = {
        "config": asdict(cfg),
        "llm_preset": cfg.soft_prompt.llm_preset,
        "embed_rms": bridge.embed_rms,
        "epoch": epoch,
        "val_loss": float(val_loss),
        "adapter_params": jax.tree.map(np.asarray, pure),
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_adapter_checkpoint(bridge: FrozenCausalLMBridge, path: Path) -> dict:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    state = nnx.state(bridge.adapter, nnx.Param)
    nnx.replace_by_pure_dict(state, jax.tree.map(jnp.asarray, payload["adapter_params"]))
    nnx.update(bridge.adapter, state)
    return {k: v for k, v in payload.items() if k != "adapter_params"}


def precompute_jepa_latents(
    jepa_ckpt: Path,
    dataset_name: str,
    cache_path: Path,
    max_train: int | None = None,
    max_val: int | None = None,
) -> dict:
    """Compute and cache (z_t, z_target) on train and (z_t, z_pred) on val, then free ModernBERT."""
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    jepa_cfg = config_from_checkpoint(jepa_ckpt)
    ds_cfg = apply_dataset_preset(JEPAConfig(), dataset_name)
    rngs = nnx.Rngs(jepa_cfg.seed)

    jepa_tok = AutoTokenizer.from_pretrained(jepa_cfg.encoder.tokenizer_name)
    backbone = load_modernbert_with_lora(
        jepa_cfg.encoder.preset, rank=jepa_cfg.encoder.lora_rank
    )
    model = LanguageJEPA(
        LanguageJEPAEncoder.from_config(jepa_cfg, backbone, rngs=rngs),
        build_predictor(jepa_cfg, rngs=rngs),
    )
    load_trainable_checkpoint(model, jepa_ckpt)

    def load_texts(split: str, limit: int | None):
        raw = load_dataset(
            ds_cfg.data.dataset_name,
            ds_cfg.data.dataset_subset,
            split=split,
            streaming=ds_cfg.data.streaming,
        )
        xs, ys, cs = _extract_raw_columns(raw, ds_cfg, max_examples=limit)
        return xs, ys, cs

    tr_x, tr_y, _ = load_texts(
        ds_cfg.data.train_split, max_train or ds_cfg.data.max_train_examples
    )
    va_x, va_y, _ = load_texts(
        ds_cfg.data.val_split, max_val or ds_cfg.data.max_val_examples
    )

    print(
        f"Precomputing frozen JEPA latents for {dataset_name} "
        f"(train={len(tr_x)}, val={len(va_x)})..."
    )
    tr_zt = encode_text_list(
        model.encoder, jepa_tok, tr_x, max_length=jepa_cfg.max_length, batch_size=32
    )
    tr_zy = encode_text_list(
        model.encoder, jepa_tok, tr_y, max_length=jepa_cfg.max_length, batch_size=32
    )
    va_zt = encode_text_list(
        model.encoder, jepa_tok, va_x, max_length=jepa_cfg.max_length, batch_size=32
    )
    va_zy = encode_text_list(
        model.encoder, jepa_tok, va_y, max_length=jepa_cfg.max_length, batch_size=32
    )

    # Predict validation z_pred via Flow Matching (mean of 4 ODE draws) for realistic eval
    @nnx.jit
    def sample_batch(pred, zx, key):
        return pred.sample(zx, key, cond=None)

    def predict_all(zt_arr: np.ndarray, seed_offset: int) -> np.ndarray:
        parts = []
        bs = 32
        base_key = jax.random.PRNGKey(jepa_cfg.seed + seed_offset)
        for b_idx, start in enumerate(range(0, len(zt_arr), bs)):
            end = min(start + bs, len(zt_arr))
            valid = end - start
            zx = jnp.asarray(_pad_to_batch_size(zt_arr[start:end], bs), dtype=jnp.float32)
            draws = [
                np.asarray(
                    sample_batch(
                        model.predictor, zx, jax.random.fold_in(base_key, b_idx * 8 + m)
                    )[:valid],
                    dtype=jnp.float32,
                )
                for m in range(4)
            ]
            parts.append(np.mean(np.stack(draws, axis=0), axis=0))
        return np.concatenate(parts, axis=0)

    tr_zpred = predict_all(tr_zt, seed_offset=100)
    va_zpred = predict_all(va_zt, seed_offset=200)

    bundle = {
        "train_x": tr_x,
        "train_y": tr_y,
        "train_zt": tr_zt,
        "train_zy": tr_zy,
        "train_zpred": tr_zpred,
        "val_x": va_x,
        "val_y": va_y,
        "val_zt": va_zt,
        "val_zy": va_zy,
        "val_zpred": va_zpred,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(bundle, f)

    # Free ModernBERT from VRAM before loading Qwen2
    del model, backbone
    gc.collect()
    return bundle


def tokenize_lm_pairs(
    tokenizer,
    xs: list[str],
    ys: list[str],
    max_seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build fixed-length (token_ids, padding_mask, loss_mask) for causal LM adapter training."""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    n = len(xs)
    token_ids = np.full((n, max_seq_len), pad_id, dtype=np.int32)
    padding_mask = np.zeros((n, max_seq_len), dtype=np.int32)
    loss_mask = np.zeros((n, max_seq_len), dtype=np.int32)

    for i, (x_str, y_str) in enumerate(zip(xs, ys)):
        ctx = f"Request: {x_str.strip()}\nAnswer:\n"
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        tgt_ids = tokenizer.encode(y_str.strip(), add_special_tokens=False) + [eos_id]

        # Reserve space so target tokens aren't completely truncated
        max_ctx = max(16, max_seq_len // 2)
        if len(ctx_ids) > max_ctx:
            ctx_ids = ctx_ids[:max_ctx]
        rem = max_seq_len - len(ctx_ids)
        tgt_ids = tgt_ids[:rem]

        seq = ctx_ids + tgt_ids
        L = len(seq)
        token_ids[i, :L] = seq
        padding_mask[i, :L] = 1
        loss_mask[i, len(ctx_ids) : L] = 1

    return token_ids, padding_mask, loss_mask


DOMAIN_ACTION_PREFIX: dict[str, str] = {
    "nl2bash": "BASH: ",
    "spider": "SQL: ",
    "codesearchnet": "PYTHON: ",
}


def load_multi_domain_latents(
    jepa_ckpt: Path,
    dataset_names: list[str],
    max_per_domain: int = 10000,
) -> tuple[dict, dict[str, dict]]:
    """Load/precompute latent bundles for 1+ domains, balancing train sets when combined."""
    per_domain: dict[str, dict] = {}
    multi = len(dataset_names) > 1

    for ds_name in dataset_names:
        cache_path = Path(".cache/soft_prompt") / f"{jepa_ckpt.stem}_{ds_name}_v2.pkl"
        b = precompute_jepa_latents(jepa_ckpt, ds_name, cache_path)
        prefix = DOMAIN_ACTION_PREFIX.get(ds_name, "") if multi else ""
        if prefix:
            b = dict(b)
            b["train_y"] = [f"{prefix}{y.strip()}" for y in b["train_y"]]
            b["val_y"] = [f"{prefix}{y.strip()}" for y in b["val_y"]]
        per_domain[ds_name] = b

    if not multi:
        only = per_domain[dataset_names[0]]
        return only, per_domain

    # Balance training splits across domains (cap large, wrap smaller deterministically)
    target_n = min(max_per_domain, max(len(b["train_x"]) for b in per_domain.values()))
    tr_x, tr_y, tr_zt, tr_zy, tr_zpred = [], [], [], [], []
    for ds_name in dataset_names:
        b = per_domain[ds_name]
        n_avail = len(b["train_x"])
        idx = np.arange(target_n) % n_avail
        tr_x.extend([b["train_x"][i] for i in idx])
        tr_y.extend([b["train_y"][i] for i in idx])
        tr_zt.append(b["train_zt"][idx])
        tr_zy.append(b["train_zy"][idx])
        tr_zpred.append(b["train_zpred"][idx])

    merged_train = {
        "train_x": tr_x,
        "train_y": tr_y,
        "train_zt": np.concatenate(tr_zt, axis=0),
        "train_zy": np.concatenate(tr_zy, axis=0),
        "train_zpred": np.concatenate(tr_zpred, axis=0),
    }
    print(
        f"Combined soft-prompt train set: {dataset_names} "
        f"({target_n} per domain = {len(tr_x)} total, action-prefixed)",
        flush=True,
    )
    return merged_train, per_domain


def train_soft_prompt(
    cfg: JEPAConfig,
    jepa_ckpt: Path,
    dataset_name: str,
    num_epochs: int = 5,
    batch_size: int = 16,
    max_steps_per_epoch: int | None = None,
    save_best: bool = True,
) -> None:
    dataset_names = [s.strip() for s in dataset_name.split(",") if s.strip()]
    tag = "_".join(dataset_names)
    train_bundle, val_bundles = load_multi_domain_latents(jepa_ckpt, dataset_names)

    llm_tok = AutoTokenizer.from_pretrained(cfg.soft_prompt.llm_tokenizer_name)
    max_len = cfg.soft_prompt.max_seq_length

    tr_ids, tr_pmask, tr_lmask = tokenize_lm_pairs(
        llm_tok, train_bundle["train_x"], train_bundle["train_y"], max_len
    )
    tr_zt, tr_zpred = train_bundle["train_zt"], train_bundle["train_zpred"]

    val_tokenized: dict[str, dict] = {}
    for ds_name, b in val_bundles.items():
        v_ids, v_pmask, v_lmask = tokenize_lm_pairs(llm_tok, b["val_x"], b["val_y"], max_len)
        val_tokenized[ds_name] = {
            "ids": v_ids,
            "pmask": v_pmask,
            "lmask": v_lmask,
            "zt": b["val_zt"],
            "zpred": b["val_zpred"],
            "x": b["val_x"],
            "y": b["val_y"],
        }

    # Load frozen Qwen2 causal LM + trainable JEPASoftPromptAdapter
    bridge = FrozenCausalLMBridge.from_preset(cfg, rngs=nnx.Rngs(cfg.seed))
    n_adapter = sum(x.size for x in jax.tree.leaves(nnx.state(bridge.adapter, nnx.Param)))
    print(
        f"Loaded {cfg.soft_prompt.llm_preset} (embed_rms={bridge.embed_rms:.5f}) | "
        f"Trainable adapter params: {n_adapter:,}",
        flush=True,
    )

    steps_per_epoch = len(tr_ids) // batch_size
    if max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
    total_steps = max(1, steps_per_epoch * num_epochs)
    warmup_steps = max(1, int(total_steps * 0.05))

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=cfg.soft_prompt.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max(total_steps, warmup_steps + 1),
        end_value=cfg.soft_prompt.learning_rate * 0.05,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr_schedule, weight_decay=1e-2),
    )
    optimizer = nnx.Optimizer(bridge, tx, wrt=nnx.Param)

    @nnx.jit
    def train_step(m, opt, zt, zy, ids, pmask, lmask):
        def loss_fn(mod):
            return mod.loss(zt, zy, ids, pmask, lmask)

        loss, grads = nnx.value_and_grad(loss_fn)(m)
        opt.update(m, grads)
        return loss

    @nnx.jit
    def eval_step(m, zt, zy, ids, pmask, lmask):
        return m.loss(zt, zy, ids, pmask, lmask)

    def evaluate_split(v: dict, *, zero_latents: bool = False) -> float:
        losses = []
        n = len(v["ids"])
        zeros = jnp.zeros((batch_size, cfg.latent_dim), jnp.float32) if zero_latents else None
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            if end - start < batch_size:
                break
            zt_b = zeros if zero_latents else jnp.asarray(v["zt"][start:end], jnp.float32)
            zp_b = zeros if zero_latents else jnp.asarray(v["zpred"][start:end], jnp.float32)
            loss = eval_step(
                bridge,
                zt_b,
                zp_b,
                jnp.asarray(v["ids"][start:end], jnp.int32),
                jnp.asarray(v["pmask"][start:end], jnp.int32),
                jnp.asarray(v["lmask"][start:end], jnp.int32),
            )
            losses.append(float(loss))
        return float(np.mean(losses)) if losses else float("nan")

    def evaluate_all_val(*, zero_latents: bool = False) -> tuple[float, dict[str, float]]:
        per_ds = {
            ds_name: evaluate_split(v, zero_latents=zero_latents)
            for ds_name, v in val_tokenized.items()
        }
        macro = float(np.mean(list(per_ds.values())))
        return macro, per_ds

    zero_macro, zero_per = evaluate_all_val(zero_latents=True)
    step0_macro, step0_per = evaluate_all_val(zero_latents=False)
    detail_0 = " | ".join(f"{k}={v:.4f} (zero={zero_per[k]:.4f})" for k, v in step0_per.items())
    print(f"[Step 0] val_ce={step0_macro:.4f} | {detail_0}", flush=True)

    best_val = step0_macro
    ckpt_path = Path(cfg.train.checkpoint_dir) / f"best_soft_prompt_{tag}.pkl"
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        rng = np.random.default_rng(cfg.seed + epoch)
        perm = rng.permutation(len(tr_ids))
        pbar = tqdm(
            range(steps_per_epoch),
            desc=f"Epoch {epoch}/{num_epochs}",
            dynamic_ncols=True,
        )
        for step_idx in pbar:
            idx = perm[step_idx * batch_size : (step_idx + 1) * batch_size]
            loss = train_step(
                bridge,
                optimizer,
                jnp.asarray(tr_zt[idx], jnp.float32),
                jnp.asarray(tr_zpred[idx], jnp.float32),
                jnp.asarray(tr_ids[idx], jnp.int32),
                jnp.asarray(tr_pmask[idx], jnp.int32),
                jnp.asarray(tr_lmask[idx], jnp.int32),
            )
            if step_idx == 0 or (step_idx + 1) % 10 == 0 or step_idx + 1 == steps_per_epoch:
                pbar.set_postfix(
                    ce=f"{float(loss):.3f}",
                    lr=f"{float(lr_schedule(global_step)):.1e}",
                )
            global_step += 1

        val_macro, val_per = evaluate_all_val(zero_latents=False)
        marker = ""
        if save_best and val_macro < best_val:
            best_val = val_macro
            save_adapter_checkpoint(bridge, ckpt_path, cfg=cfg, epoch=epoch, val_loss=val_macro)
            marker = f"  * saved {ckpt_path}"
        detail = " | ".join(f"{k}={v:.4f}" for k, v in val_per.items())
        print(f"[Epoch {epoch}] val_ce={val_macro:.4f} ({detail}){marker}", flush=True)

    # Free training JIT caches and reload best validation adapter before decoding
    del optimizer
    jax.clear_caches()
    gc.collect()
    if save_best and ckpt_path.exists():
        meta = load_adapter_checkpoint(bridge, ckpt_path)
        print(
            f"\nReloaded best adapter checkpoint: {ckpt_path} "
            f"(epoch={meta['epoch']}, val_ce={meta['val_loss']:.4f})",
            flush=True,
        )

    # Qualitative decoding preview on 3 unseen validation prompts per domain using JEPA z_pred
    print("\n=== Sample Decodings (using JEPA Flow z_pred -> Frozen Qwen2) ===")
    for ds_name, v in val_tokenized.items():
        print(f"\n--- {ds_name} ---")
        for i in range(min(3, len(v["ids"]))):
            ctx_str = f"Request: {v['x'][i].strip()}\nAnswer:\n"
            ctx_ids = jnp.asarray([llm_tok.encode(ctx_str, add_special_tokens=False)], dtype=jnp.int32)
            gen = bridge.generate(
                jnp.asarray(v["zt"][i : i + 1], jnp.float32),
                jnp.asarray(v["zpred"][i : i + 1], jnp.float32),
                ctx_ids,
                max_new_tokens=48,
                eos_token_id=llm_tok.eos_token_id,
            )
            decoded = llm_tok.decode(np.asarray(gen[0]), skip_special_tokens=True).strip()
            print(f"\nQ:    {v['x'][i]}")
            print(f"TRUE: {v['y'][i]}")
            print(f"GEN:  {decoded}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train JEPASoftPromptAdapter on frozen Qwen2.")
    parser.add_argument(
        "--jepa-checkpoint",
        type=Path,
        default=Path("checkpoints/best_jepa_mixed_flow.pkl"),
    )
    parser.add_argument("--dataset", type=str, default="spider")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--scale",
        type=str,
        choices=["local", "a100", "v6e-4"],
        default="local",
        help="Hardware scale preset ('local' = Qwen2.5-Coder-0.5B, 'a100'/'v6e-4' = Qwen2.5-Coder-1.5B)",
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = JEPAConfig()
    if args.scale != "local":
        apply_scale_preset(cfg, args.scale)
    if args.max_seq_length is not None:
        cfg.soft_prompt.max_seq_length = args.max_seq_length
    elif args.scale == "local":
        cfg.soft_prompt.max_seq_length = 128
    cfg.soft_prompt.learning_rate = args.lr

    if args.smoke_test:
        train_soft_prompt(
            cfg,
            args.jepa_checkpoint,
            args.dataset,
            num_epochs=1,
            batch_size=args.batch_size,
            max_steps_per_epoch=3,
            save_best=False,
        )
    else:
        train_soft_prompt(
            cfg,
            args.jepa_checkpoint,
            args.dataset,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            save_best=True,
        )
