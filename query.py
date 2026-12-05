import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from datasets import load_dataset
from flax import nnx
from transformers import AutoTokenizer

from config import (
    DataConfig,
    EncoderConfig,
    JEPAConfig,
    PredictorConfig,
    SIGRegConfig,
    TrainConfig,
    apply_dataset_preset,
)
from data import _extract_raw_columns
from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
from eval import _pad_to_batch_size
from predictor import build_predictor
from train import LanguageJEPA, load_trainable_checkpoint


def config_from_checkpoint(ckpt_path: Path) -> JEPAConfig:
    """Reconstruct JEPAConfig from a self-describing checkpoint."""
    with open(ckpt_path, "rb") as f:
        payload = pickle.load(f)
    if not (isinstance(payload, dict) and "config" in payload and payload["config"]):
        return JEPAConfig()
    c = payload["config"]
    enc_dict = dict(c["encoder"])
    # Older checkpoints trained before attentive pooling used masked mean pooling
    enc_dict.setdefault("pooling", "mean")
    return JEPAConfig(
        latent_dim=c["latent_dim"],
        max_length=c["max_length"],
        seed=c["seed"],
        encoder=EncoderConfig(**enc_dict),
        predictor=PredictorConfig(**c["predictor"]),
        sigreg=SIGRegConfig(**c["sigreg"]),
        data=DataConfig(**c["data"]),
        train=TrainConfig(**c["train"]),
    )


@nnx.jit
def _encode_texts_jit(encoder, ids, mask):
    return encoder(ids, mask, training=False)


def encode_text_list(
    encoder: LanguageJEPAEncoder,
    tokenizer,
    texts: list[str],
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode a list of texts into float32 latents without JIT shape recompiles."""
    tok = tokenizer(
        texts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="np",
    )
    ids_all = np.asarray(tok["input_ids"], dtype=np.int32)
    mask_all = np.asarray(tok["attention_mask"], dtype=np.int32)

    out = []
    n = len(texts)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        valid = end - start
        ids = jnp.asarray(_pad_to_batch_size(ids_all[start:end], batch_size), jnp.int32)
        mask = jnp.asarray(_pad_to_batch_size(mask_all[start:end], batch_size), jnp.int32)
        z = _encode_texts_jit(encoder, ids, mask)
        out.append(np.asarray(z[:valid], dtype=np.float32))
    return np.concatenate(out, axis=0)


def build_target_index(
    cfg: JEPAConfig,
    encoder: LanguageJEPAEncoder,
    tokenizer,
    domains: list[str],
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Encode unique validation targets across all requested domains."""
    seen: set[tuple[str, str]] = set()
    entries: list[tuple[str, str]] = []

    for domain in domains:
        sub_cfg = apply_dataset_preset(JEPAConfig(), domain)
        raw = load_dataset(
            sub_cfg.data.dataset_name,
            sub_cfg.data.dataset_subset,
            split=sub_cfg.data.val_split,
            streaming=sub_cfg.data.streaming,
        )
        _, ys, _ = _extract_raw_columns(
            raw, sub_cfg, max_examples=sub_cfg.data.max_val_examples
        )
        for text in ys:
            key = (domain, text)
            if key not in seen:
                seen.add(key)
                entries.append(key)

    texts = [t for _, t in entries]
    latents = encode_text_list(
        encoder, tokenizer, texts, max_length=cfg.max_length, batch_size=32
    )
    return latents, entries


def predict_latents(
    model: LanguageJEPA,
    tokenizer,
    cfg: JEPAConfig,
    prompt: str,
    cond_text: str | None = None,
    num_samples: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Predict target latent (mean over M Flow samples) + sample spread (uncertainty)."""
    z_x = jnp.asarray(
        encode_text_list(
            model.encoder, tokenizer, [prompt], max_length=cfg.max_length, batch_size=1
        ),
        dtype=jnp.float32,
    )
    z_c = None
    if cond_text and cfg.predictor.cond_dim > 0:
        c_max = cfg.data.cond_max_length or cfg.max_length
        z_c = jnp.asarray(
            encode_text_list(
                model.encoder, tokenizer, [cond_text], max_length=c_max, batch_size=1
            ),
            dtype=jnp.float32,
        )

    base_key = jax.random.PRNGKey(seed)
    m = 1 if cfg.predictor.kind == "mlp" else max(1, num_samples)
    samples = []
    for i in range(m):
        s = model.predictor.sample(z_x, jax.random.fold_in(base_key, i), cond=z_c)
        samples.append(np.asarray(s[0], dtype=np.float32))
    stacked = np.stack(samples, axis=0)  # (M, D)
    mean_z = np.mean(stacked, axis=0)
    spread = float(np.mean(np.std(stacked, axis=0))) if m > 1 else 0.0
    return mean_z, spread


def retrieve_top_k(
    z_hat: np.ndarray,
    index_latents: np.ndarray,
    entries: list[tuple[str, str]],
    top_k: int = 5,
) -> list[dict]:
    """Rank indexed targets by L2 distance to z_hat (also reporting cosine similarity)."""
    diffs = index_latents - z_hat[None, :]
    l2_dists = np.linalg.norm(diffs, axis=-1)

    z_norm = z_hat / max(float(np.linalg.norm(z_hat)), 1e-8)
    idx_norms = index_latents / np.maximum(
        np.linalg.norm(index_latents, axis=-1, keepdims=True), 1e-8
    )
    cos_sims = idx_norms @ z_norm

    order = np.argsort(l2_dists)[:top_k]
    results = []
    for rank, idx in enumerate(order, start=1):
        domain, text = entries[int(idx)]
        results.append(
            {
                "rank": rank,
                "domain": domain,
                "l2": float(l2_dists[idx]),
                "cos": float(cos_sims[idx]),
                "text": text,
            }
        )
    return results


def print_results(results: list[dict], spread: float, num_samples: int) -> None:
    print(f"\nFlow spread across {num_samples} samples (uncertainty): {spread:.4f}")
    print("-" * 72)
    for r in results:
        snippet = r["text"].replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220] + "..."
        print(
            f"#{r['rank']} [{r['domain']}]  L2={r['l2']:.2f} | Cos={r['cos']:.3f}\n"
            f"   {snippet}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive latent retrieval & candidate reranking for Language JEPA."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_jepa_mixed_flow.pkl"),
        help="Path to saved JEPA checkpoint",
    )
    parser.add_argument("--prompt", type=str, default=None, help="Single-shot prompt text")
    parser.add_argument("--cond", type=str, default=None, help="Optional action/cond text")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="Custom candidate answers to score & rank instead of searching the val index",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of nearest matches")
    parser.add_argument("--samples", type=int, default=8, help="Flow Matching ODE samples")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Domains to index (defaults to checkpoint's mix_slots or single dataset)",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    cfg = config_from_checkpoint(args.checkpoint)
    rngs = nnx.Rngs(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)

    backbone = load_modernbert_with_lora(cfg.encoder.preset, rank=cfg.encoder.lora_rank)
    model = LanguageJEPA(
        LanguageJEPAEncoder.from_config(cfg, backbone, rngs=rngs),
        build_predictor(cfg, rngs=rngs),
    )
    meta = load_trainable_checkpoint(model, args.checkpoint)
    ep = meta.get("epoch") if isinstance(meta, dict) else "?"
    print(f"Loaded {args.checkpoint} (predictor={cfg.predictor.kind}, epoch={ep})")

    # Mode 1: Direct candidate reranking (no need to build the full val index)
    if args.candidates is not None:
        if not args.prompt:
            raise ValueError("--prompt is required when using --candidates")
        z_hat, spread = predict_latents(
            model, tokenizer, cfg, args.prompt, cond_text=args.cond, num_samples=args.samples
        )
        cand_latents = encode_text_list(
            model.encoder, tokenizer, args.candidates, max_length=cfg.max_length, batch_size=len(args.candidates)
        )
        entries = [("candidate", c) for c in args.candidates]
        results = retrieve_top_k(z_hat, cand_latents, entries, top_k=len(args.candidates))
        print_results(results, spread, args.samples)
        return

    # Mode 2: Build pooled multi-domain validation target index
    if args.domains is not None:
        domains = args.domains
    elif cfg.data.mix_slots is not None:
        domains = list(cfg.data.mix_slots.keys())
    else:
        domains = [cfg.data.name]

    print(f"Indexing unique validation targets across {domains}...")
    index_latents, entries = build_target_index(cfg, model.encoder, tokenizer, domains)
    print(f"Indexed {len(entries):,} unique targets. Ready!\n")

    if args.prompt is not None:
        z_hat, spread = predict_latents(
            model, tokenizer, cfg, args.prompt, cond_text=args.cond, num_samples=args.samples
        )
        results = retrieve_top_k(z_hat, index_latents, entries, top_k=args.top_k)
        print_results(results, spread, args.samples)
        return

    # Interactive REPL
    active_cond: str | None = args.cond
    print("Commands: type any prompt | ':cond <text>' to set action | ':cond' to clear | 'q' to quit")
    while True:
        cond_tag = f" [cond={active_cond!r}]" if active_cond else ""
        try:
            line = input(f"\nprompt{cond_tag} > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line or line.lower() in {"q", "quit", "exit"}:
            if line.lower() in {"q", "quit", "exit"}:
                break
            continue
        if line.startswith(":cond"):
            rest = line[len(":cond") :].strip()
            active_cond = rest if rest else None
            print(f"Condition set to: {active_cond!r}")
            continue

        z_hat, spread = predict_latents(
            model, tokenizer, cfg, line, cond_text=active_cond, num_samples=args.samples
        )
        results = retrieve_top_k(z_hat, index_latents, entries, top_k=args.top_k)
        print_results(results, spread, args.samples)


if __name__ == "__main__":
    main()
