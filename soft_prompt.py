import os

os.environ["KERAS_BACKEND"] = "jax"

import jax
import jax.numpy as jnp
import keras
import keras_hub
import optax
from flax import nnx

from config import JEPAConfig
from encoder import FrozenVar  # also applies mixed_bfloat16 + XLA attention patch


class JEPASoftPromptAdapter(nnx.Module):
    """Projects a JEPA latent transition (z_t, z_target) into K soft prefix tokens.

    Critical design invariants (from architecture-context.md):
    1. Gradient isolation via stop_gradient on z_t and z_target so causal LM CE
       never distorts the SIGReg latent manifold.
    2. Explicit transition delta features: [z_t, z_target, z_target - z_t] in R^(3D).
    3. Embedding-norm calibration: LayerNorm(use_bias=False) * target_embed_rms
       matching the frozen causal LM's empirical token embedding RMS.
    """

    def __init__(
        self,
        jepa_dim: int = 256,
        llm_dim: int = 896,
        num_prefix_tokens: int = 8,
        hidden_dim: int = 1024,
        target_embed_rms: float = 0.04,
        *,
        rngs: nnx.Rngs,
    ):
        self.jepa_dim = jepa_dim
        self.llm_dim = llm_dim
        self.num_prefix_tokens = num_prefix_tokens
        self.target_embed_rms = float(target_embed_rms)

        self.fc1 = nnx.Linear(jepa_dim * 3, hidden_dim, use_bias=False, rngs=rngs)
        self.norm1 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_dim, num_prefix_tokens * llm_dim, rngs=rngs)
        self.slot_embeddings = nnx.Param(
            jax.random.normal(rngs.params(), (1, num_prefix_tokens, llm_dim)) * 0.02
        )
        self.out_norm = nnx.LayerNorm(llm_dim, use_bias=False, rngs=rngs)

    def __call__(self, z_t: jax.Array, z_target: jax.Array) -> jax.Array:
        z_t = jax.lax.stop_gradient(z_t.astype(jnp.float32))
        z_target = jax.lax.stop_gradient(z_target.astype(jnp.float32))

        h = jnp.concatenate([z_t, z_target, z_target - z_t], axis=-1)
        h = nnx.gelu(self.norm1(self.fc1(h)))
        prefix = self.fc2(h).reshape(z_t.shape[0], self.num_prefix_tokens, self.llm_dim)
        prefix = prefix + self.slot_embeddings[...]
        return self.out_norm(prefix) * self.target_embed_rms


def _build_prefix_causal_model(backbone) -> tuple[keras.Model, float]:
    """Wrap a frozen Qwen2Backbone so it accepts (prefix_embeds, token_ids, padding_mask).

    Reuses the exact frozen layer weights from `backbone` (zero duplication) and
    returns `(prefix_model, empirical_embed_rms)`.
    """
    hidden_dim = int(backbone.hidden_dim)

    # Compute empirical RMS of the frozen token embedding table for norm calibration
    emb_table = jnp.asarray(backbone.token_embedding.embeddings.value, dtype=jnp.float32)
    embed_rms = float(jnp.sqrt(jnp.mean(emb_table**2)))

    prefix_in = keras.Input(shape=(None, hidden_dim), dtype="float32", name="prefix_embeds")
    token_ids_in = keras.Input(shape=(None,), dtype="int32", name="token_ids")
    full_mask_in = keras.Input(shape=(None,), dtype="int32", name="full_mask")

    tok_embeds = backbone.token_embedding(token_ids_in)
    prefix_cast = keras.ops.cast(prefix_in, tok_embeds.dtype)
    x = keras.ops.concatenate([prefix_cast, tok_embeds], axis=1)

    for layer in backbone.layers:
        if layer.name.startswith("transformer_layer_"):
            x = layer(x, decoder_padding_mask=full_mask_in, training=False)

    x = backbone.get_layer("sequence_output_layernorm")(x)
    logits = backbone.token_embedding(x, reverse=True)

    prefix_model = keras.Model(
        inputs={
            "prefix_embeds": prefix_in,
            "token_ids": token_ids_in,
            "full_mask": full_mask_in,
        },
        outputs=logits,
        name="qwen2_soft_prompt_decoder",
    )
    return prefix_model, embed_rms


@nnx.jit
def _decode_step_logits(
    mod: "FrozenCausalLMBridge",
    zt: jax.Array,
    ztgt: jax.Array,
    seq: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    return mod(zt, ztgt, seq, mask)


class FrozenCausalLMBridge(nnx.Module):
    """Combines a trainable JEPASoftPromptAdapter with a completely frozen Qwen2 LM."""

    def __init__(
        self,
        keras_backbone,
        jepa_dim: int = 256,
        num_prefix_tokens: int = 8,
        adapter_hidden_dim: int = 1024,
        *,
        rngs: nnx.Rngs,
    ):
        prefix_model, embed_rms = _build_prefix_causal_model(keras_backbone)
        self._prefix_model = prefix_model
        self.num_prefix_tokens = num_prefix_tokens
        self.llm_dim = int(keras_backbone.hidden_dim)
        self.embed_rms = embed_rms

        # Freeze ALL causal LM weights in bfloat16 inside FrozenVar (halves VRAM on 8 GB GPUs)
        self.frozen_trainable = nnx.List(
            [
                FrozenVar(jnp.asarray(v.value, dtype=jnp.bfloat16))
                for v in prefix_model.trainable_variables
            ]
        )
        self.frozen_non_trainable = nnx.List(
            [
                FrozenVar(jnp.asarray(v.value, dtype=jnp.bfloat16))
                for v in prefix_model.non_trainable_variables
            ]
        )

        self.adapter = JEPASoftPromptAdapter(
            jepa_dim=jepa_dim,
            llm_dim=self.llm_dim,
            num_prefix_tokens=num_prefix_tokens,
            hidden_dim=adapter_hidden_dim,
            target_embed_rms=embed_rms,
            rngs=rngs,
        )

    @classmethod
    def from_preset(
        cls,
        cfg: JEPAConfig,
        *,
        rngs: nnx.Rngs,
    ) -> "FrozenCausalLMBridge":
        backbone = keras_hub.models.Qwen2Backbone.from_preset(cfg.soft_prompt.llm_preset)
        return cls(
            keras_backbone=backbone,
            jepa_dim=cfg.latent_dim,
            num_prefix_tokens=cfg.soft_prompt.num_prefix_tokens,
            adapter_hidden_dim=cfg.soft_prompt.hidden_dim,
            rngs=rngs,
        )

    def __call__(
        self,
        z_t: jax.Array,
        z_target: jax.Array,
        token_ids: jax.Array,
        padding_mask: jax.Array,
    ) -> jax.Array:
        """Return next-token logits of shape (B, K + L, vocab_size) in float32."""
        prefix_embeds = self.adapter(z_t, z_target)  # (B, K, D_llm)
        prefix_mask = jnp.ones((token_ids.shape[0], self.num_prefix_tokens), dtype=jnp.int32)
        full_mask = jnp.concatenate([prefix_mask, padding_mask.astype(jnp.int32)], axis=1)
        lm_trainable = [v[...] for v in self.frozen_trainable]
        lm_non_trainable = [v[...] for v in self.frozen_non_trainable]

        logits, _ = self._prefix_model.stateless_call(
            lm_trainable,
            lm_non_trainable,
            {
                "prefix_embeds": prefix_embeds,
                "token_ids": token_ids,
                "full_mask": full_mask,
            },
            training=False,
        )
        return logits.astype(jnp.float32)

    def loss(
        self,
        z_t: jax.Array,
        z_target: jax.Array,
        token_ids: jax.Array,
        padding_mask: jax.Array,
        loss_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Causal next-token cross-entropy over target tokens only (strictly float32).

        Position K - 1 (last soft prefix token) predicts token_ids[:, 0],
        position K predicts token_ids[:, 1], ..., position K + L - 2 predicts token_ids[:, L - 1].
        """
        k = self.num_prefix_tokens
        logits = self(z_t, z_target, token_ids, padding_mask)  # (B, K + L, V)
        pred_logits = logits[:, k - 1 : -1, :]  # (B, L, V) aligned with token_ids[:, 0:L]

        per_tok_loss = optax.softmax_cross_entropy_with_integer_labels(
            pred_logits, token_ids
        )
        mask = (
            padding_mask.astype(jnp.float32)
            if loss_mask is None
            else (padding_mask * loss_mask).astype(jnp.float32)
        )
        return jnp.sum(per_tok_loss * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    def generate(
        self,
        z_t: jax.Array,
        z_target: jax.Array,
        context_ids: jax.Array,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        key: jax.Array | None = None,
    ) -> jax.Array:
        """Autoregressively decode tokens conditioned on (z_t, z_target) + symbolic context_ids."""
        batch_size, ctx_len = context_ids.shape
        # Bucket padded length to multiples of 64 to prevent XLA recompilation across prompts
        total_len = ((ctx_len + max_new_tokens + 63) // 64) * 64
        seq = jnp.zeros((batch_size, total_len), dtype=jnp.int32)
        seq = seq.at[:, :ctx_len].set(context_ids.astype(jnp.int32))
        mask = jnp.zeros((batch_size, total_len), dtype=jnp.int32)
        mask = mask.at[:, :ctx_len].set(1)

        k = self.num_prefix_tokens
        base_key = jax.random.PRNGKey(0) if key is None else key

        for step in range(max_new_tokens):
            cur_len = ctx_len + step
            logits = _decode_step_logits(self, z_t, z_target, seq, mask)
            # Logit at position (k + cur_len - 1) predicts the next token at cur_len
            next_logits = logits[:, k + cur_len - 1, :]
            if temperature > 0.0:
                step_key = jax.random.fold_in(base_key, step)
                next_tok = jax.random.categorical(step_key, next_logits / temperature).astype(
                    jnp.int32
                )
            else:
                next_tok = jnp.argmax(next_logits, axis=-1).astype(jnp.int32)

            seq = seq.at[:, cur_len].set(next_tok)
            mask = mask.at[:, cur_len].set(1)
            if eos_token_id is not None and bool(jnp.all(next_tok == eos_token_id)):
                return seq[:, ctx_len : cur_len + 1]

        return seq[:, ctx_len:]


if __name__ == "__main__":
    # Fast smoke test on a tiny Qwen2Backbone (no large weight download needed)
    tiny_qwen = keras_hub.models.Qwen2Backbone(
        vocabulary_size=1024,
        num_layers=2,
        num_query_heads=4,
        num_key_value_heads=2,
        hidden_dim=128,
        intermediate_dim=256,
    )
    bridge = FrozenCausalLMBridge(
        keras_backbone=tiny_qwen,
        jepa_dim=256,
        num_prefix_tokens=8,
        adapter_hidden_dim=256,
        rngs=nnx.Rngs(0),
    )

    n_trainable = sum(x.size for x in jax.tree.leaves(nnx.state(bridge, nnx.Param)))
    n_frozen = sum(x.size for x in jax.tree.leaves(nnx.state(bridge, FrozenVar)))
    print(f"Auto-calibrated embed_rms: {bridge.embed_rms:.5f}")
    print(f"Adapter trainable params:  {n_trainable:,}")
    print(f"Frozen LM params:          {n_frozen:,}")

    optimizer = nnx.Optimizer(bridge, optax.adamw(3e-4), wrt=nnx.Param)

    key = jax.random.PRNGKey(0)
    z_t = jax.random.normal(key, (4, 256), dtype=jnp.float32)
    z_target = jax.random.normal(jax.random.PRNGKey(1), (4, 256), dtype=jnp.float32)
    token_ids = jax.random.randint(jax.random.PRNGKey(2), (4, 24), 1, 1000, dtype=jnp.int32)
    padding_mask = jnp.ones((4, 24), dtype=jnp.int32)
    loss_mask = jnp.concatenate(
        [jnp.zeros((4, 8), dtype=jnp.int32), jnp.ones((4, 16), dtype=jnp.int32)], axis=1
    )

    adapter_before = bridge.adapter.fc1.kernel[...].copy()
    lm_before = bridge.frozen_trainable[0][...].copy()

    # Verify stop_gradient isolation wrt z_t and z_target
    def loss_wrt_latents(zt, ztgt):
        return bridge.loss(zt, ztgt, token_ids, padding_mask, loss_mask)

    grad_zt, grad_ztgt = jax.grad(loss_wrt_latents, argnums=(0, 1))(z_t, z_target)
    latents_isolated = bool(
        jnp.all(grad_zt == 0.0) and jnp.all(grad_ztgt == 0.0)
    )

    compile_count = [0]

    @nnx.jit
    def train_step(m, opt, zt, ztgt, ids, pmask, lmask):
        compile_count[0] += 1

        def loss_fn(mod):
            return mod.loss(zt, ztgt, ids, pmask, lmask)

        loss, grads = nnx.value_and_grad(loss_fn)(m)
        opt.update(m, grads)
        return loss

    l1 = train_step(bridge, optimizer, z_t, z_target, token_ids, padding_mask, loss_mask)
    l2 = train_step(bridge, optimizer, z_t, z_target, token_ids, padding_mask, loss_mask)

    adapter_updated = bool(not jnp.allclose(adapter_before, bridge.adapter.fc1.kernel[...]))
    lm_frozen = bool(jnp.allclose(lm_before, bridge.frozen_trainable[0][...]))

    gen_ids = bridge.generate(z_t[:2], z_target[:2], token_ids[:2, :8], max_new_tokens=6)

    print(f"Step 1 loss: {float(l1):.4f} | Step 2 loss: {float(l2):.4f}")
    print(f"Has NaNs:          {bool(jnp.isnan(l2))}")
    print(f"JIT compile count: {compile_count[0]}")
    print(f"Latents isolated:  {latents_isolated}")
    print(f"Adapter updated:   {adapter_updated}")
    print(f"Frozen LM intact:  {lm_frozen}")
    print(f"Generated shape:   {gen_ids.shape}, dtype={gen_ids.dtype}")
