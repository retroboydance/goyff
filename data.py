from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Iterator, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from datasets import load_dataset

from config import JEPAConfig


class PairBatch(NamedTuple):
    x_ids: jax.Array
    x_mask: jax.Array
    y_ids: jax.Array
    y_mask: jax.Array
    c_ids: jax.Array | None = None
    c_mask: jax.Array | None = None


@dataclass
class TokenizedPairDataset:
    """In-memory tokenized (x, y[, cond]) dataset with fixed-length int32 arrays."""

    x_ids: np.ndarray
    x_mask: np.ndarray
    y_ids: np.ndarray
    y_mask: np.ndarray
    c_ids: np.ndarray | None = None
    c_mask: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.x_ids.shape[0])

    @property
    def has_cond(self) -> bool:
        return self.c_ids is not None and self.c_mask is not None

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
    ) -> Iterator[PairBatch]:
        n = len(self)
        indices = np.arange(n)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)

        end = (n // batch_size) * batch_size if drop_last else n
        for start in range(0, end, batch_size):
            idx = indices[start : start + batch_size]
            yield PairBatch(
                x_ids=jnp.asarray(self.x_ids[idx], dtype=jnp.int32),
                x_mask=jnp.asarray(self.x_mask[idx], dtype=jnp.int32),
                y_ids=jnp.asarray(self.y_ids[idx], dtype=jnp.int32),
                y_mask=jnp.asarray(self.y_mask[idx], dtype=jnp.int32),
                c_ids=(
                    jnp.asarray(self.c_ids[idx], dtype=jnp.int32)
                    if self.c_ids is not None
                    else None
                ),
                c_mask=(
                    jnp.asarray(self.c_mask[idx], dtype=jnp.int32)
                    if self.c_mask is not None
                    else None
                ),
            )


class MixedPairDataset:
    """Stratified multi-domain batcher mixing fixed per-domain slots in every batch.

    Conditioned datasets (has_cond=True) are always placed first in each batch so
    `c_ids` / `c_mask` have static shape (B_cond, L_cond) with zero dummy tokens.
    """

    def __init__(
        self,
        datasets: dict[str, TokenizedPairDataset],
        slots: dict[str, int],
    ):
        # Order conditioned datasets first so cond occupies contiguous prefix [0:B_cond]
        ordered_names = sorted(
            slots.keys(), key=lambda name: (not datasets[name].has_cond, name)
        )
        self.names = ordered_names
        self.datasets = {k: datasets[k] for k in ordered_names}
        self.slots = {k: int(slots[k]) for k in ordered_names}
        self.batch_size = sum(self.slots.values())
        self.cond_batch_size = sum(
            self.slots[k] for k in ordered_names if self.datasets[k].has_cond
        )

    def __len__(self) -> int:
        return sum(len(ds) for ds in self.datasets.values())

    def iter_batches(
        self,
        steps_per_epoch: int,
        seed: int = 0,
    ) -> Iterator[PairBatch]:
        rngs = {
            name: np.random.default_rng(seed + i * 1009)
            for i, name in enumerate(self.names)
        }
        perms = {
            name: rngs[name].permutation(len(self.datasets[name]))
            for name in self.names
        }
        cursors = {name: 0 for name in self.names}

        def next_indices(name: str, k: int) -> np.ndarray:
            n = len(self.datasets[name])
            out = []
            rem = k
            while rem > 0:
                avail = n - cursors[name]
                if avail == 0:
                    perms[name] = rngs[name].permutation(n)
                    cursors[name] = 0
                    avail = n
                take = min(rem, avail)
                out.append(perms[name][cursors[name] : cursors[name] + take])
                cursors[name] += take
                rem -= take
            return np.concatenate(out, axis=0)

        for _ in range(steps_per_epoch):
            x_ids_parts, x_mask_parts = [], []
            y_ids_parts, y_mask_parts = [], []
            c_ids_parts, c_mask_parts = [], []

            for name in self.names:
                ds = self.datasets[name]
                idx = next_indices(name, self.slots[name])
                x_ids_parts.append(ds.x_ids[idx])
                x_mask_parts.append(ds.x_mask[idx])
                y_ids_parts.append(ds.y_ids[idx])
                y_mask_parts.append(ds.y_mask[idx])
                if ds.has_cond:
                    assert ds.c_ids is not None and ds.c_mask is not None
                    c_ids_parts.append(ds.c_ids[idx])
                    c_mask_parts.append(ds.c_mask[idx])

            yield PairBatch(
                x_ids=jnp.asarray(np.concatenate(x_ids_parts, axis=0), dtype=jnp.int32),
                x_mask=jnp.asarray(np.concatenate(x_mask_parts, axis=0), dtype=jnp.int32),
                y_ids=jnp.asarray(np.concatenate(y_ids_parts, axis=0), dtype=jnp.int32),
                y_mask=jnp.asarray(np.concatenate(y_mask_parts, axis=0), dtype=jnp.int32),
                c_ids=(
                    jnp.asarray(np.concatenate(c_ids_parts, axis=0), dtype=jnp.int32)
                    if c_ids_parts
                    else None
                ),
                c_mask=(
                    jnp.asarray(np.concatenate(c_mask_parts, axis=0), dtype=jnp.int32)
                    if c_mask_parts
                    else None
                ),
            )


_DOCSTRING_RE = re.compile(
    r'(\s*(?:r|u|f)?(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'))',
    re.MULTILINE,
)


def _clean_pair(x_val: str, y_val: str, strip_x: bool) -> tuple[str, str]:
    if not strip_x:
        return x_val, y_val
    # Remove embedded opening triple-quoted docstring and any literal x echo
    cleaned_y = _DOCSTRING_RE.sub("", y_val, count=1)
    if x_val and x_val in cleaned_y:
        cleaned_y = cleaned_y.replace(x_val, "")
    return x_val.strip(), cleaned_y.strip()


def _extract_raw_columns(
    raw,
    cfg: JEPAConfig,
    max_examples: int | None = None,
    skip_examples: int = 0,
) -> tuple[list[str], list[str], list[str] | None]:
    """Extract flat (x, y[, cond]) text lists, optionally flattening or streaming."""
    x_field = cfg.data.x_field
    y_field = cfg.data.y_field
    c_field = cfg.data.cond_field
    flatten_field = cfg.data.flatten_field
    strip_x = cfg.data.strip_x_from_y

    if flatten_field is not None:
        xs: list[str] = []
        ys: list[str] = []
        cs: list[str] | None = [] if c_field is not None else None
        skipped = 0
        items_iter = (
            (row.get(flatten_field) for row in raw)
            if cfg.data.streaming
            else raw[flatten_field]
        )
        for items in items_iter:
            if not items:
                continue
            for item in items:
                x_val = item.get(x_field)
                y_val = item.get(y_field)
                if not x_val or not y_val:
                    continue
                x_val, y_val = _clean_pair(x_val, y_val, strip_x)
                if not x_val or not y_val:
                    continue
                if c_field is not None:
                    c_val = item.get(c_field)
                    if not c_val:
                        continue
                if skipped < skip_examples:
                    skipped += 1
                    continue
                if c_field is not None:
                    assert cs is not None
                    cs.append(item.get(c_field))
                xs.append(x_val)
                ys.append(y_val)
                if max_examples is not None and len(xs) >= max_examples:
                    return xs, ys, cs
        return xs, ys, cs

    if cfg.data.streaming:
        xs = []
        ys = []
        cs = [] if c_field is not None else None
        skipped = 0
        for row in raw:
            x_val = row.get(x_field)
            y_val = row.get(y_field)
            if not x_val or not y_val or x_val == y_val:
                continue
            x_val, y_val = _clean_pair(x_val, y_val, strip_x)
            if not x_val or not y_val:
                continue
            if c_field is not None:
                c_val = row.get(c_field)
                if not c_val:
                    continue
            if skipped < skip_examples:
                skipped += 1
                continue
            if c_field is not None:
                assert cs is not None
                cs.append(row.get(c_field))
            xs.append(x_val)
            ys.append(y_val)
            if max_examples is not None and len(xs) >= max_examples:
                break
        return xs, ys, cs

    raw_xs = list(raw[x_field])
    raw_ys = list(raw[y_field])
    raw_cs = list(raw[c_field]) if c_field is not None else None
    if max_examples is not None:
        raw_xs = raw_xs[:max_examples]
        raw_ys = raw_ys[:max_examples]
        if raw_cs is not None:
            raw_cs = raw_cs[:max_examples]
    if strip_x:
        pairs = [_clean_pair(x, y, True) for x, y in zip(raw_xs, raw_ys)]
        raw_xs = [p[0] for p in pairs]
        raw_ys = [p[1] for p in pairs]
    return raw_xs, raw_ys, raw_cs


def load_pair_dataset(
    cfg: JEPAConfig,
    tokenizer,
    split: str,
    max_examples: int | None = None,
    is_train: bool | None = None,
) -> TokenizedPairDataset:
    """Load and tokenize any paired/conditioned HF dataset using cfg.data fields."""
    if is_train is None:
        is_train = split == cfg.data.train_split and (
            cfg.data.train_split != cfg.data.val_split
        )
    skip_examples = cfg.data.train_stream_skip if is_train else 0

    if max_examples is None:
        max_examples = (
            cfg.data.max_train_examples if is_train else cfg.data.max_val_examples
        )
    max_len = cfg.max_length
    c_max_len = cfg.data.cond_max_length or max_len

    # Local .npz cache for streamed datasets so they only stream once and work offline
    cache_path: Path | None = None
    if cfg.data.streaming:
        split_tag = "train" if is_train else "val"
        key_str = (
            f"{cfg.data.dataset_name}|{cfg.data.dataset_subset}|{cfg.data.data_files}|"
            f"{split}|{split_tag}|{skip_examples}|"
            f"{cfg.encoder.tokenizer_name}|{max_len}|{c_max_len}|"
            f"{max_examples}|{cfg.data.strip_x_from_y}"
        )
        digest = hashlib.sha256(key_str.encode()).hexdigest()[:12]
        cache_dir = Path(".cache/tokenized")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cfg.data.name}_{split_tag}_{digest}.npz"
        if cache_path.exists():
            npz = np.load(cache_path)
            return TokenizedPairDataset(
                x_ids=npz["x_ids"],
                x_mask=npz["x_mask"],
                y_ids=npz["y_ids"],
                y_mask=npz["y_mask"],
                c_ids=npz["c_ids"] if "c_ids" in npz else None,
                c_mask=npz["c_mask"] if "c_mask" in npz else None,
            )

    load_kwargs = {"split": split, "streaming": cfg.data.streaming}
    if cfg.data.data_files is not None:
        load_kwargs["data_files"] = cfg.data.data_files
    raw = load_dataset(
        cfg.data.dataset_name,
        cfg.data.dataset_subset,
        **load_kwargs,
    )

    # Fast Arrow-cached path when no flattening, streaming, stripping, or subsampling is needed
    if (
        cfg.data.flatten_field is None
        and not cfg.data.streaming
        and not cfg.data.strip_x_from_y
        and max_examples is None
    ):
        x_field = cfg.data.x_field
        y_field = cfg.data.y_field
        c_field = cfg.data.cond_field

        def tokenize_batch(examples):
            x_tok = tokenizer(
                examples[x_field],
                padding="max_length",
                max_length=max_len,
                truncation=True,
            )
            y_tok = tokenizer(
                examples[y_field],
                padding="max_length",
                max_length=max_len,
                truncation=True,
            )
            out = {
                "x_ids": x_tok["input_ids"],
                "x_mask": x_tok["attention_mask"],
                "y_ids": y_tok["input_ids"],
                "y_mask": y_tok["attention_mask"],
            }
            if c_field is not None:
                c_tok = tokenizer(
                    examples[c_field],
                    padding="max_length",
                    max_length=c_max_len,
                    truncation=True,
                )
                out["c_ids"] = c_tok["input_ids"]
                out["c_mask"] = c_tok["attention_mask"]
            return out

        tokenized = raw.map(
            tokenize_batch,
            batched=True,
            remove_columns=raw.column_names,
        )
        tokenized.set_format(type="numpy")
        return TokenizedPairDataset(
            x_ids=np.asarray(tokenized["x_ids"], dtype=np.int32),
            x_mask=np.asarray(tokenized["x_mask"], dtype=np.int32),
            y_ids=np.asarray(tokenized["y_ids"], dtype=np.int32),
            y_mask=np.asarray(tokenized["y_mask"], dtype=np.int32),
            c_ids=(
                np.asarray(tokenized["c_ids"], dtype=np.int32)
                if c_field is not None
                else None
            ),
            c_mask=(
                np.asarray(tokenized["c_mask"], dtype=np.int32)
                if c_field is not None
                else None
            ),
        )

    xs, ys, cs = _extract_raw_columns(
        raw, cfg, max_examples=max_examples, skip_examples=skip_examples
    )
    x_tok = tokenizer(
        xs, padding="max_length", max_length=max_len, truncation=True, return_tensors="np"
    )
    y_tok = tokenizer(
        ys, padding="max_length", max_length=max_len, truncation=True, return_tensors="np"
    )
    c_ids = None
    c_mask = None
    if cs is not None:
        c_tok = tokenizer(
            cs, padding="max_length", max_length=c_max_len, truncation=True, return_tensors="np"
        )
        c_ids = np.asarray(c_tok["input_ids"], dtype=np.int32)
        c_mask = np.asarray(c_tok["attention_mask"], dtype=np.int32)

    ds_out = TokenizedPairDataset(
        x_ids=np.asarray(x_tok["input_ids"], dtype=np.int32),
        x_mask=np.asarray(x_tok["attention_mask"], dtype=np.int32),
        y_ids=np.asarray(y_tok["input_ids"], dtype=np.int32),
        y_mask=np.asarray(y_tok["attention_mask"], dtype=np.int32),
        c_ids=c_ids,
        c_mask=c_mask,
    )
    if cache_path is not None:
        save_dict = {
            "x_ids": ds_out.x_ids,
            "x_mask": ds_out.x_mask,
            "y_ids": ds_out.y_ids,
            "y_mask": ds_out.y_mask,
        }
        if ds_out.c_ids is not None and ds_out.c_mask is not None:
            save_dict["c_ids"] = ds_out.c_ids
            save_dict["c_mask"] = ds_out.c_mask
        np.savez_compressed(cache_path, **save_dict)
    return ds_out


def summarize_token_lengths(
    cfg: JEPAConfig,
    tokenizer,
    split: str,
    max_examples: int | None = 5000,
) -> None:
    """Print untruncated token-length percentiles for x, y (and cond) to guide max_length."""
    load_kwargs = {"split": split, "streaming": cfg.data.streaming}
    if cfg.data.data_files is not None:
        load_kwargs["data_files"] = cfg.data.data_files
    raw = load_dataset(
        cfg.data.dataset_name,
        cfg.data.dataset_subset,
        **load_kwargs,
    )
    xs, ys, cs = _extract_raw_columns(raw, cfg, max_examples=max_examples)
    fields = [("x", cfg.data.x_field, xs), ("y", cfg.data.y_field, ys)]
    if cs is not None and cfg.data.cond_field is not None:
        fields.append(("cond", cfg.data.cond_field, cs))

    for label, field_name, texts in fields:
        lengths = np.array(
            [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
        )
        p50, p95, p99, mx = np.percentile(lengths, [50, 95, 99, 100])
        print(
            f"[{split}] {label} ({field_name}, n={len(texts)}) token lengths: "
            f"p50={int(p50)} p95={int(p95)} p99={int(p99)} max={int(mx)}"
        )


if __name__ == "__main__":
    import optax
    from flax import nnx
    from transformers import AutoTokenizer

    from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
    from losses import jepa_loss
    from predictor import MLPPredictor

    cfg = JEPAConfig()
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)

    # 1. Inspect untruncated token lengths on Spider train + val
    summarize_token_lengths(cfg, tokenizer, cfg.data.train_split)
    summarize_token_lengths(cfg, tokenizer, cfg.data.val_split)

    # 2. Load tokenized datasets
    train_ds = load_pair_dataset(cfg, tokenizer, cfg.data.train_split)
    val_ds = load_pair_dataset(cfg, tokenizer, cfg.data.val_split)
    print(
        f"Loaded train={len(train_ds)} val={len(val_ds)} "
        f"(shape={train_ds.x_ids.shape}, dtype={train_ds.x_ids.dtype})"
    )

    # 3. Smoke test 2 real Spider batches through encoder + predictor + SIGReg
    rngs = nnx.Rngs(cfg.seed)
    backbone = load_modernbert_with_lora(
        preset=cfg.encoder.preset,
        rank=cfg.encoder.lora_rank,
    )
    encoder = LanguageJEPAEncoder(
        keras_backbone=backbone,
        in_dim=cfg.encoder.in_dim,
        proj_hidden_dim=cfg.encoder.proj_hidden_dim,
        latent_dim=cfg.latent_dim,
        rngs=rngs,
    )
    predictor = MLPPredictor.from_config(cfg, rngs=rngs)

    class JointJEPA(nnx.Module):
        def __init__(self, enc, pred):
            self.encoder = enc
            self.predictor = pred

    model = JointJEPA(encoder, predictor)
    optimizer = nnx.Optimizer(model, optax.adamw(1e-4), wrt=nnx.Param)

    compile_count = [0]

    @nnx.jit
    def train_step(m, opt, step_key, batch: PairBatch):
        compile_count[0] += 1

        def loss_fn(mod):
            z_x = mod.encoder(batch.x_ids, batch.x_mask, training=False)
            z_y = mod.encoder(batch.y_ids, batch.y_mask, training=False)
            z_y_hat = mod.predictor(z_x, cond=None)
            return jepa_loss(z_x, z_y, z_y_hat, step_key, cfg.sigreg)

        (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return metrics

    key = jax.random.PRNGKey(cfg.seed)
    batch_iter = train_ds.iter_batches(
        batch_size=cfg.data.batch_size, shuffle=True, drop_last=True, seed=cfg.seed
    )
    b1 = next(batch_iter)
    b2 = next(batch_iter)

    m1 = train_step(model, optimizer, jax.random.fold_in(key, 0), b1)
    m2 = train_step(model, optimizer, jax.random.fold_in(key, 1), b2)

    has_nans = any(bool(jnp.isnan(v)) for v in m2.values())
    print(
        f"Batch 1 (B={cfg.data.batch_size}): "
        f"total={float(m1['total']):.4f} pred={float(m1['pred']):.4f} sigreg={float(m1['sigreg']):.4f}"
    )
    print(
        f"Batch 2 (B={cfg.data.batch_size}): "
        f"total={float(m2['total']):.4f} pred={float(m2['pred']):.4f} sigreg={float(m2['sigreg']):.4f}"
    )
    print(f"Has NaNs: {has_nans} | JIT compile count: {compile_count[0]}")
