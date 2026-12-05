import os

os.environ["KERAS_BACKEND"] = "jax"

import jax

if not getattr(jax.nn.dot_product_attention, "_is_xla_patched", False):
    _orig_dpa = jax.nn.dot_product_attention

    def _xla_dpa(*args, **kwargs):
        kwargs["implementation"] = "xla"
        return _orig_dpa(*args, **kwargs)

    _xla_dpa._is_xla_patched = True
    jax.nn.dot_product_attention = _xla_dpa

import jax.numpy as jnp
import keras
import keras_hub
import optax
from flax import nnx
from transformers import AutoTokenizer

# Use mixed_bfloat16 for stable gradients; disable cuDNN flash attention
# to avoid the (1 vs seq_len) broadcast mask error in ModernBERT.
keras.config.set_dtype_policy("mixed_bfloat16")
keras.config.disable_flash_attention()


def load_modernbert_with_lora(
    preset: str = "modern_bert_large_en",
    rank: int = 32,
):
    backbone = keras_hub.models.ModernBertBackbone.from_preset(preset)

    # KerasHub's default enable_lora() targets "query"/"value" layers, which
    # misses ModernBERT's fused QKV and GeGLU layers. Discover all LoRA-capable
    # linear layers explicitly so both attention and MLP projections get adapters.
    target_layer_names = sorted(
        {
            layer.name
            for layer in backbone._flatten_layers()
            if isinstance(layer, (keras.layers.Dense, keras.layers.EinsumDense))
            and hasattr(layer, "enable_lora")
        }
    )
    backbone.enable_lora(rank=rank, target_layer_names=target_layer_names)

    # Enable per-layer gradient checkpointing on all transformer blocks so
    # dual-branch (x, y) JEPA batches fit comfortably in 8 GB VRAM.
    remat_layer_names = [
        layer.name
        for layer in backbone.layers
        if layer.name.startswith("transformer_layer_")
    ]
    remat_scope = keras.RematScope(
        mode="list_of_layers", layer_names=remat_layer_names
    )
    for layer in backbone.layers:
        if layer.name in remat_layer_names:
            layer._remat_mode = remat_scope

    return backbone


class FrozenVar(nnx.Variable):
    """Marker type for frozen backbone variables, distinct from nnx.Param."""


class LanguageJEPAEncoder(nnx.Module):
    def __init__(
        self,
        keras_backbone,
        in_dim: int = 768,
        proj_hidden_dim: int = 1536,
        latent_dim: int = 256,
        pooling: str = "attention",
        *,
        rngs: nnx.Rngs,
    ):
        if pooling not in {"attention", "mean"}:
            raise ValueError(f"Unknown pooling={pooling!r}; expected 'attention' or 'mean'")

        self._backbone = keras_backbone
        self.pooling = pooling

        # Keras variables use .value; wrap them in nnx.List so NNX tracks them.
        self.lora_params = nnx.List(
            [
                nnx.Param(jnp.asarray(v.value))
                for v in keras_backbone.trainable_variables
            ]
        )
        self.frozen_vars = nnx.List(
            [
                FrozenVar(jnp.asarray(v.value))
                for v in keras_backbone.non_trainable_variables
            ]
        )

        # Optional learned attentive pooling so negation/flags/operators aren't diluted
        if pooling == "attention":
            self.pool_attn = nnx.Linear(in_dim, 1, rngs=rngs)

        # 2-layer MLP projector (LayerNorm between layers, no trailing norm for SIGReg)
        self.fc1 = nnx.Linear(in_dim, proj_hidden_dim, use_bias=False, rngs=rngs)
        self.norm = nnx.LayerNorm(proj_hidden_dim, rngs=rngs)
        self.fc2 = nnx.Linear(proj_hidden_dim, latent_dim, rngs=rngs)

    @classmethod
    def from_config(cls, cfg, keras_backbone, *, rngs: nnx.Rngs) -> "LanguageJEPAEncoder":
        return cls(
            keras_backbone=keras_backbone,
            in_dim=cfg.encoder.in_dim,
            proj_hidden_dim=cfg.encoder.proj_hidden_dim,
            latent_dim=cfg.latent_dim,
            pooling=cfg.encoder.pooling,
            rngs=rngs,
        )

    def __call__(
        self,
        token_ids: jax.Array,
        padding_mask: jax.Array,
        training: bool = False,
    ) -> jax.Array:
        trainable = [p[...] for p in self.lora_params]
        frozen = [v[...] for v in self.frozen_vars]

        hidden_states, _ = self._backbone.stateless_call(
            trainable,
            frozen,
            {"token_ids": token_ids, "padding_mask": padding_mask},
            training=training,
        )

        # Upcast to float32 before pooling, projection, and SIGReg
        hidden_states = hidden_states.astype(jnp.float32)

        if self.pooling == "attention":
            logits = self.pool_attn(hidden_states).squeeze(-1)  # (B, L)
            logits = jnp.where(padding_mask > 0, logits, -1e9)
            weights = jax.nn.softmax(logits, axis=-1)[..., None]  # (B, L, 1)
            pooled = jnp.sum(hidden_states * weights, axis=1)
        else:
            mask = padding_mask[..., None].astype(jnp.float32)
            pooled = jnp.sum(hidden_states * mask, axis=1) / jnp.maximum(
                jnp.sum(mask, axis=1), 1e-6
            )

        # 2-layer MLP projection onto the JEPA latent space
        x = self.fc1(pooled)
        x = self.norm(x)
        x = nnx.gelu(x)
        z = self.fc2(x)
        return z


if __name__ == "__main__":
    from config import JEPAConfig

    cfg = JEPAConfig()

    # 1. Load ModernBERT with LoRA and matching tokenizer from config
    backbone = load_modernbert_with_lora(cfg.encoder.preset, rank=cfg.encoder.lora_rank)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)

    # 2. Build a fixed-length dummy batch (avoids JIT recompilation)
    texts = [
        "Get all of the patient IDs from the patient table",
        "SELECT DISTINCT patient_id FROM patients",
        "Count the number of admissions in 2026",
        "SELECT COUNT(*) FROM admissions WHERE year = 2026",
    ]
    batch = tokenizer(
        texts,
        padding="max_length",
        max_length=cfg.max_length,
        truncation=True,
        return_tensors="np",
    )
    token_ids = jnp.asarray(batch["input_ids"], dtype=jnp.int32)
    padding_mask = jnp.asarray(batch["attention_mask"], dtype=jnp.int32)

    # 3. Initialize the Flax NNX encoder wrapper
    encoder = LanguageJEPAEncoder.from_config(cfg, backbone, rngs=nnx.Rngs(cfg.seed))

    trainable_state = nnx.state(encoder, nnx.Param)
    frozen_state = nnx.state(encoder, FrozenVar)
    n_trainable = sum(x.size for x in jax.tree.leaves(trainable_state))
    n_frozen = sum(x.size for x in jax.tree.leaves(frozen_state))
    print(f"LoRA tensors attached:         {len(encoder.lora_params)}")
    print(f"Trainable params (LoRA + MLP): {n_trainable:,}")
    print(f"Frozen params (ModernBERT):    {n_frozen:,}")

    # 4. Verify JIT-compiled forward pass
    @nnx.jit
    def forward(model, ids, mask):
        return model(ids, mask, training=False)

    z = forward(encoder, token_ids, padding_mask)
    print(
        f"Output shape: {z.shape}, dtype: {z.dtype}, has NaNs: {bool(jnp.isnan(z).any())}"
    )

    # 5. Verify JIT-compiled backward pass + Optax update through stateless_call
    optimizer = nnx.Optimizer(encoder, optax.adamw(1e-4), wrt=nnx.Param)

    lora_before = [p[...].copy() for p in encoder.lora_params]
    mlp_before = encoder.fc1.kernel[...].copy()
    frozen_before = encoder.frozen_vars[0][...].copy()

    @nnx.jit
    def dummy_train_step(model, opt, ids, mask):
        def loss_fn(m):
            latents = m(ids, mask, training=False)
            return jnp.mean((latents - 1.0) ** 2)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        opt.update(model, grads)
        return loss

    loss = dummy_train_step(encoder, optimizer, token_ids, padding_mask)

    mlp_changed = bool(not jnp.allclose(mlp_before, encoder.fc1.kernel[...]))
    lora_changed = any(
        bool(not jnp.allclose(b, p[...]))
        for b, p in zip(lora_before, encoder.lora_params)
    )
    frozen_unchanged = bool(jnp.allclose(frozen_before, encoder.frozen_vars[0][...]))
    print(f"Dummy step loss:      {float(loss):.4f}")
    print(f"MLP weights updated:  {mlp_changed}")
    print(f"LoRA weights updated: {lora_changed}")
    print(f"Base weights frozen:  {frozen_unchanged}")
