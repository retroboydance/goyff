import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from data import TokenizedPairDataset


def effective_rank(z: jax.Array, eps: float = 1e-12) -> float:
    """Compute RankMe / Roy-Vetterli effective rank of centered latents (N, D)."""
    z = jnp.asarray(z, dtype=jnp.float32)
    z_centered = z - jnp.mean(z, axis=0, keepdims=True)
    s = jnp.linalg.svd(z_centered, full_matrices=False, compute_uv=False)
    p = s / jnp.maximum(jnp.sum(s), eps)
    entropy = -jnp.sum(p * jnp.log(p + eps))
    return float(jnp.exp(entropy))


def latent_stats(z: jax.Array) -> dict[str, float]:
    """Summary isotropy / anti-collapse diagnostics for latents of shape (N, D)."""
    z = jnp.asarray(z, dtype=jnp.float32)
    per_dim_std = jnp.std(z, axis=0)
    return {
        "erank": effective_rank(z),
        "std_mean": float(jnp.mean(per_dim_std)),
        "std_min": float(jnp.min(per_dim_std)),
    }


def retrieval_recall_at_k(
    queries: jax.Array,
    targets: jax.Array,
    ks: tuple[int, ...] = (1, 5),
    metric: str = "l2",
    target_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute Recall@k for matching query[i] -> target[i] across all N pairs.

    When `target_ids` (shape (N, L)) is provided, any target j whose token
    sequence equals target_ids[i] counts as a valid hit—avoiding false misses
    from exact ties when multiple queries share the same target text.
    """
    q = jnp.asarray(queries, dtype=jnp.float32)
    t = jnp.asarray(targets, dtype=jnp.float32)
    n = q.shape[0]

    if metric == "cosine":
        q_norm = q / jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        t_norm = t / jnp.maximum(jnp.linalg.norm(t, axis=-1, keepdims=True), 1e-8)
        scores = q_norm @ t_norm.T  # higher is better
    elif metric == "l2":
        # Negative squared L2 distance (higher is better)
        q_sq = jnp.sum(q**2, axis=-1, keepdims=True)
        t_sq = jnp.sum(t**2, axis=-1, keepdims=True).T
        scores = -(q_sq + t_sq - 2.0 * (q @ t.T))
    else:
        raise ValueError(f"Unknown metric: {metric!r} (expected 'l2' or 'cosine')")

    max_k = min(max(ks), n)
    _, topk_idx = jax.lax.top_k(scores, max_k)  # (N, max_k)

    if target_ids is not None:
        _, group_ids = np.unique(target_ids, axis=0, return_inverse=True)
        group_ids = jnp.asarray(group_ids, dtype=jnp.int32)
        retrieved_groups = group_ids[topk_idx]
        expected_groups = group_ids[:, None]
    else:
        retrieved_groups = topk_idx
        expected_groups = jnp.arange(n)[:, None]

    out = {}
    for k in ks:
        k_eff = min(k, n)
        hits = jnp.any(retrieved_groups[:, :k_eff] == expected_groups, axis=-1)
        out[f"R@{k}"] = float(jnp.mean(hits))
    return out


def _pad_to_batch_size(arr: np.ndarray, batch_size: int) -> np.ndarray:
    n = arr.shape[0]
    if n == batch_size:
        return arr
    pad_shape = ((0, batch_size - n),) + ((0, 0),) * (arr.ndim - 1)
    return np.pad(arr, pad_shape, mode="constant", constant_values=0)


@nnx.jit
def _encode_and_predict(enc, pred, eval_key, x_ids, x_mask, y_ids, y_mask):
    z_x = enc(x_ids, x_mask, training=False)
    z_y = enc(y_ids, y_mask, training=False)
    z_y_hat = pred.sample(z_x, eval_key, cond=None)
    return z_x, z_y, z_y_hat


@nnx.jit
def _encode_and_predict_cond(
    enc, pred, eval_key, x_ids, x_mask, y_ids, y_mask, c_ids, c_mask
):
    z_x = enc(x_ids, x_mask, training=False)
    z_y = enc(y_ids, y_mask, training=False)
    z_c = enc(c_ids, c_mask, training=False)
    z_y_hat = pred.sample(z_x, eval_key, cond=z_c)
    return z_x, z_y, z_y_hat


@nnx.jit
def _pool_backbone(enc, token_ids, padding_mask):
    # Zero out LoRA adapters so the baseline always reflects the true frozen base model.
    zero_lora = [jnp.zeros_like(p[...]) for p in enc.lora_params]
    frozen = [v[...] for v in enc.frozen_vars]
    hidden, _ = enc._backbone.stateless_call(
        zero_lora,
        frozen,
        {"token_ids": token_ids, "padding_mask": padding_mask},
        training=False,
    )
    hidden = hidden.astype(jnp.float32)
    mask = padding_mask[..., None].astype(jnp.float32)
    return jnp.sum(hidden * mask, axis=1) / jnp.maximum(jnp.sum(mask, axis=1), 1e-6)


def _to_device(arr: np.ndarray, data_sharding=None) -> jax.Array:
    x = jnp.asarray(arr, dtype=jnp.int32)
    return jax.device_put(x, data_sharding) if data_sharding is not None else x


def evaluate_jepa(
    encoder,
    predictor,
    dataset: TokenizedPairDataset,
    batch_size: int,
    seed: int = 0,
    data_sharding=None,
) -> dict[str, float]:
    """Evaluate JEPA encoder + predictor on a full dataset without JIT recompiles."""
    n = len(dataset)
    zx_list, zy_list, zhat_list = [], [], []
    base_key = jax.random.PRNGKey(seed)

    for batch_idx, start in enumerate(range(0, n, batch_size)):
        end = min(start + batch_size, n)
        valid = end - start

        x_ids = _to_device(_pad_to_batch_size(dataset.x_ids[start:end], batch_size), data_sharding)
        x_mask = _to_device(_pad_to_batch_size(dataset.x_mask[start:end], batch_size), data_sharding)
        y_ids = _to_device(_pad_to_batch_size(dataset.y_ids[start:end], batch_size), data_sharding)
        y_mask = _to_device(_pad_to_batch_size(dataset.y_mask[start:end], batch_size), data_sharding)

        batch_key = jax.random.fold_in(base_key, batch_idx)
        if dataset.has_cond:
            assert dataset.c_ids is not None and dataset.c_mask is not None
            c_ids = _to_device(_pad_to_batch_size(dataset.c_ids[start:end], batch_size), data_sharding)
            c_mask = _to_device(_pad_to_batch_size(dataset.c_mask[start:end], batch_size), data_sharding)
            z_x, z_y, z_y_hat = _encode_and_predict_cond(
                encoder, predictor, batch_key, x_ids, x_mask, y_ids, y_mask, c_ids, c_mask
            )
        else:
            z_x, z_y, z_y_hat = _encode_and_predict(
                encoder, predictor, batch_key, x_ids, x_mask, y_ids, y_mask
            )
        zx_list.append(np.asarray(z_x[:valid]))
        zy_list.append(np.asarray(z_y[:valid]))
        zhat_list.append(np.asarray(z_y_hat[:valid]))

    all_zx = jnp.asarray(np.concatenate(zx_list, axis=0), dtype=jnp.float32)
    all_zy = jnp.asarray(np.concatenate(zy_list, axis=0), dtype=jnp.float32)
    all_zhat = jnp.asarray(np.concatenate(zhat_list, axis=0), dtype=jnp.float32)

    pred_mse = float(jnp.mean((all_zhat - all_zy) ** 2))
    l2_rec = retrieval_recall_at_k(
        all_zhat, all_zy, ks=(1, 5), metric="l2", target_ids=dataset.y_ids
    )
    cos_rec = retrieval_recall_at_k(
        all_zhat, all_zy, ks=(1, 5), metric="cosine", target_ids=dataset.y_ids
    )
    zx_stats = latent_stats(all_zx)
    zy_stats = latent_stats(all_zy)

    return {
        "val_pred_mse": pred_mse,
        "l2_R@1": l2_rec["R@1"],
        "l2_R@5": l2_rec["R@5"],
        "cos_R@1": cos_rec["R@1"],
        "cos_R@5": cos_rec["R@5"],
        "zx_erank": zx_stats["erank"],
        "zy_erank": zy_stats["erank"],
        "zx_std": zx_stats["std_mean"],
        "zy_std": zy_stats["std_mean"],
    }


def evaluate_frozen_baseline(
    encoder,
    dataset: TokenizedPairDataset,
    batch_size: int,
    data_sharding=None,
) -> dict[str, float]:
    """Evaluate raw frozen ModernBERT pooled hidden states (h_x -> h_y) via cosine retrieval."""
    n = len(dataset)
    hx_list, hy_list = [], []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        valid = end - start

        x_ids = _to_device(_pad_to_batch_size(dataset.x_ids[start:end], batch_size), data_sharding)
        x_mask = _to_device(_pad_to_batch_size(dataset.x_mask[start:end], batch_size), data_sharding)
        y_ids = _to_device(_pad_to_batch_size(dataset.y_ids[start:end], batch_size), data_sharding)
        y_mask = _to_device(_pad_to_batch_size(dataset.y_mask[start:end], batch_size), data_sharding)

        hx = _pool_backbone(encoder, x_ids, x_mask)
        hy = _pool_backbone(encoder, y_ids, y_mask)
        hx_list.append(np.asarray(hx[:valid]))
        hy_list.append(np.asarray(hy[:valid]))

    all_hx = jnp.asarray(np.concatenate(hx_list, axis=0), dtype=jnp.float32)
    all_hy = jnp.asarray(np.concatenate(hy_list, axis=0), dtype=jnp.float32)

    cos_rec = retrieval_recall_at_k(
        all_hx, all_hy, ks=(1, 5), metric="cosine", target_ids=dataset.y_ids
    )
    hx_stats = latent_stats(all_hx)
    hy_stats = latent_stats(all_hy)

    return {
        "baseline_cos_R@1": cos_rec["R@1"],
        "baseline_cos_R@5": cos_rec["R@5"],
        "baseline_hx_erank": hx_stats["erank"],
        "baseline_hy_erank": hy_stats["erank"],
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from config import JEPAConfig
    from data import load_pair_dataset
    from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
    from predictor import build_predictor

    cfg = JEPAConfig()
    rngs = nnx.Rngs(cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)
    val_ds = load_pair_dataset(cfg, tokenizer, cfg.data.val_split)

    backbone = load_modernbert_with_lora(
        preset=cfg.encoder.preset,
        rank=cfg.encoder.lora_rank,
    )
    encoder = LanguageJEPAEncoder.from_config(cfg, backbone, rngs=rngs)
    predictor = build_predictor(cfg, rngs=rngs)

    print(f"Evaluating on {cfg.data.dataset_name} [{cfg.data.val_split}] (N={len(val_ds)}, L={cfg.max_length})...")
    base_metrics = evaluate_frozen_baseline(encoder, val_ds, batch_size=cfg.data.batch_size)
    jepa_metrics = evaluate_jepa(encoder, predictor, val_ds, batch_size=cfg.data.batch_size)

    print("Frozen ModernBERT baseline:", {k: round(v, 4) for k, v in base_metrics.items()})
    print("Untrained JEPA (step 0):   ", {k: round(v, 4) for k, v in jepa_metrics.items()})
