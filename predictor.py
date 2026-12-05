import math

import jax
import jax.numpy as jnp
from flax import nnx

from config import JEPAConfig


def sinusoidal_timestep_embedding(t: jax.Array, dim: int) -> jax.Array:
    """Embed continuous timesteps t in [0, 1] into sinusoidal features of size `dim`.

    Supports any leading batch/sample dimensions: shape (..., 1) or (...) -> (..., dim).
    """
    t = jnp.asarray(t, dtype=jnp.float32)
    if t.ndim > 0 and t.shape[-1] == 1:
        t = t[..., 0]
    half = dim // 2
    freqs = jnp.exp(
        -math.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / max(half, 1)
    )
    # Scale t in [0, 1] by 1000 so frequencies span a useful range (DiT convention)
    args = (t[..., None] * 1000.0) * freqs
    emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    if dim % 2 == 1:
        emb = jnp.pad(emb, ((0, 0),) * (emb.ndim - 1) + ((0, 1),))
    return emb


class MLPPredictor(nnx.Module):
    """Phase 1: Domain-agnostic deterministic MLP predictor: (z_x, cond) -> z_y_hat.

    Operates strictly in float32 with no trailing normalization so predicted
    latents live in the same unconstrained isotropic Gaussian space targeted
    by SIGReg.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        cond_dim: int = 0,
        num_hidden_layers: int = 2,
        use_residual: bool = False,
        *,
        rngs: nnx.Rngs,
    ):
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")

        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.use_residual = use_residual

        in_dim = latent_dim + cond_dim
        layers = []
        norms = []
        for i in range(num_hidden_layers):
            layer_in = in_dim if i == 0 else hidden_dim
            layers.append(
                nnx.Linear(layer_in, hidden_dim, use_bias=False, rngs=rngs)
            )
            norms.append(nnx.LayerNorm(hidden_dim, rngs=rngs))

        self.hidden_layers = nnx.List(layers)
        self.hidden_norms = nnx.List(norms)
        self.out_proj = nnx.Linear(hidden_dim, latent_dim, rngs=rngs)
        if cond_dim > 0:
            self.null_cond = nnx.Param(jnp.zeros((cond_dim,), dtype=jnp.float32))

    @classmethod
    def from_config(cls, cfg: JEPAConfig, *, rngs: nnx.Rngs) -> "MLPPredictor":
        return cls(
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.predictor.hidden_dim,
            cond_dim=cfg.predictor.cond_dim,
            num_hidden_layers=cfg.predictor.num_hidden_layers,
            use_residual=cfg.predictor.use_residual,
            rngs=rngs,
        )

    def __call__(
        self,
        z_x: jax.Array,
        cond: jax.Array | None = None,
    ) -> jax.Array:
        z_x = z_x.astype(jnp.float32)

        if self.cond_dim > 0:
            batch_size = z_x.shape[0]
            if cond is None:
                cond_full = jnp.broadcast_to(
                    self.null_cond[...], (batch_size, self.cond_dim)
                )
            elif cond.shape[0] < batch_size:
                pad_n = batch_size - cond.shape[0]
                null_pad = jnp.broadcast_to(
                    self.null_cond[...], (pad_n, self.cond_dim)
                )
                cond_full = jnp.concatenate(
                    [cond.astype(jnp.float32), null_pad], axis=0
                )
            else:
                cond_full = cond.astype(jnp.float32)
            x = jnp.concatenate([z_x, cond_full], axis=-1)
        else:
            if cond is not None:
                raise ValueError(
                    "Predictor was configured with cond_dim=0, but received cond"
                )
            x = z_x

        for layer, norm in zip(self.hidden_layers, self.hidden_norms):
            x = nnx.gelu(norm(layer(x)))

        z_y_hat = self.out_proj(x)
        if self.use_residual:
            z_y_hat = z_x + z_y_hat
        return z_y_hat

    def loss(
        self,
        z_x: jax.Array,
        z_y: jax.Array,
        key: jax.Array,
        cond: jax.Array | None = None,
        stop_grad_target: bool = False,
    ) -> jax.Array:
        del key  # deterministic predictor does not need randomness
        z_y = z_y.astype(jnp.float32)
        target = jax.lax.stop_gradient(z_y) if stop_grad_target else z_y
        z_y_hat = self(z_x, cond=cond)
        return jnp.mean((z_y_hat - target) ** 2)

    def sample(
        self,
        z_x: jax.Array,
        key: jax.Array,
        cond: jax.Array | None = None,
    ) -> jax.Array:
        del key
        return self(z_x, cond=cond)


class AdaLNBlock(nnx.Module):
    """Residual MLP block with AdaLN-Zero conditioning (DiT / MAR style).

    The conditioning vector `c` (combining timestep t and context z_x) predicts
    per-feature shift, scale, and residual gate. Initializing the modulation
    projection to zero makes every block start as an identity mapping.
    """

    def __init__(self, hidden_dim: int, *, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(
            hidden_dim, use_scale=False, use_bias=False, rngs=rngs
        )
        self.adaLN_mod = nnx.Linear(
            hidden_dim,
            3 * hidden_dim,
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.fc1 = nnx.Linear(hidden_dim, hidden_dim * 2, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_dim * 2, hidden_dim, rngs=rngs)

    def __call__(self, x: jax.Array, c: jax.Array) -> jax.Array:
        shift, scale, gate = jnp.split(self.adaLN_mod(nnx.silu(c)), 3, axis=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(nnx.silu(self.fc1(h)))
        return x + gate * h


class AdaLNFlowPredictor(nnx.Module):
    """Phase 2: AdaLN-MLP Conditional Flow Matching (CFM) predictor.

    Learns a conditional velocity field v_theta(z_t, t, z_x, cond) transporting
    standard Gaussian noise z_0 ~ N(0, I) at t=0 to target latent z_1 = z_y at t=1
    along the straight-line path z_t = (1 - t) * z_0 + t * z_y.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        cond_dim: int = 0,
        num_blocks: int = 3,
        time_embed_dim: int = 128,
        num_train_samples: int = 4,
        num_sample_steps: int = 16,
        *,
        rngs: nnx.Rngs,
    ):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.time_embed_dim = time_embed_dim
        self.num_train_samples = num_train_samples
        self.num_sample_steps = num_sample_steps

        # Embed continuous timestep t in [0, 1] -> hidden_dim
        self.time_fc1 = nnx.Linear(time_embed_dim, hidden_dim, rngs=rngs)
        self.time_fc2 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)

        # Embed context z_x (and optional cond) -> hidden_dim
        ctx_in_dim = latent_dim + cond_dim
        self.ctx_fc1 = nnx.Linear(ctx_in_dim, hidden_dim, rngs=rngs)
        self.ctx_fc2 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)
        if cond_dim > 0:
            self.null_cond = nnx.Param(jnp.zeros((cond_dim,), dtype=jnp.float32))

        # Noisy state z_t -> hidden_dim -> AdaLN residual blocks -> velocity in R^latent_dim
        self.in_proj = nnx.Linear(latent_dim, hidden_dim, rngs=rngs)
        self.blocks = nnx.List(
            [AdaLNBlock(hidden_dim, rngs=rngs) for _ in range(num_blocks)]
        )

        self.final_norm = nnx.LayerNorm(
            hidden_dim, use_scale=False, use_bias=False, rngs=rngs
        )
        self.final_adaLN = nnx.Linear(
            hidden_dim,
            2 * hidden_dim,
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )
        self.out_proj = nnx.Linear(hidden_dim, latent_dim, rngs=rngs)

    @classmethod
    def from_config(
        cls, cfg: JEPAConfig, *, rngs: nnx.Rngs
    ) -> "AdaLNFlowPredictor":
        return cls(
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.predictor.hidden_dim,
            cond_dim=cfg.predictor.cond_dim,
            num_blocks=cfg.predictor.num_blocks,
            time_embed_dim=cfg.predictor.time_embed_dim,
            num_train_samples=cfg.predictor.num_train_samples,
            num_sample_steps=cfg.predictor.num_sample_steps,
            rngs=rngs,
        )

    def _encode_context(
        self,
        z_x: jax.Array,
        cond: jax.Array | None = None,
    ) -> jax.Array:
        z_x = z_x.astype(jnp.float32)
        if self.cond_dim > 0:
            batch_size = z_x.shape[0]
            if cond is None:
                cond_full = jnp.broadcast_to(
                    self.null_cond[...], (batch_size, self.cond_dim)
                )
            elif cond.shape[0] < batch_size:
                pad_n = batch_size - cond.shape[0]
                null_pad = jnp.broadcast_to(
                    self.null_cond[...], (pad_n, self.cond_dim)
                )
                cond_full = jnp.concatenate(
                    [cond.astype(jnp.float32), null_pad], axis=0
                )
            else:
                cond_full = cond.astype(jnp.float32)
            ctx_in = jnp.concatenate([z_x, cond_full], axis=-1)
        else:
            if cond is not None:
                raise ValueError(
                    "Predictor was configured with cond_dim=0, but received cond"
                )
            ctx_in = z_x
        return self.ctx_fc2(nnx.silu(self.ctx_fc1(ctx_in)))

    def predict_velocity(
        self,
        z_t: jax.Array,
        t: jax.Array,
        z_x: jax.Array,
        cond: jax.Array | None = None,
        ctx_emb: jax.Array | None = None,
    ) -> jax.Array:
        """Predict velocity v_theta(z_t, t, z_x, cond) in float32."""
        z_t = z_t.astype(jnp.float32)
        t_sin = sinusoidal_timestep_embedding(t, self.time_embed_dim)
        t_emb = self.time_fc2(nnx.silu(self.time_fc1(t_sin)))

        if ctx_emb is None:
            ctx_emb = self._encode_context(z_x, cond=cond)
        c = t_emb + ctx_emb

        x = self.in_proj(z_t)
        for block in self.blocks:
            x = block(x, c)

        shift, scale = jnp.split(self.final_adaLN(nnx.silu(c)), 2, axis=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self.out_proj(x)

    def loss(
        self,
        z_x: jax.Array,
        z_y: jax.Array,
        key: jax.Array,
        cond: jax.Array | None = None,
        stop_grad_target: bool = False,
    ) -> jax.Array:
        """Conditional Flow Matching velocity loss over K random (t, z_0) draws per item."""
        z_y = z_y.astype(jnp.float32)
        target = jax.lax.stop_gradient(z_y) if stop_grad_target else z_y

        k = self.num_train_samples
        batch_size, latent_dim = target.shape
        key_noise, key_time = jax.random.split(key)

        # Sample K noise draws and K timesteps per batch item: shape (K, B, D) and (K, B, 1)
        z_0 = jax.random.normal(
            key_noise, (k, batch_size, latent_dim), dtype=jnp.float32
        )
        t = jax.random.uniform(key_time, (k, batch_size, 1), dtype=jnp.float32)

        # Straight-line interpolation z_t = (1 - t) * z_0 + t * z_1, velocity u = z_1 - z_0
        z_t = (1.0 - t) * z_0 + t * target[None, :, :]
        target_v = target[None, :, :] - z_0

        # Precompute context embedding once and broadcast across K draws
        ctx_emb = self._encode_context(z_x, cond=cond)[None, :, :]
        pred_v = self.predict_velocity(z_t, t, z_x, cond=cond, ctx_emb=ctx_emb)
        return jnp.mean((pred_v - target_v) ** 2)

    def sample(
        self,
        z_x: jax.Array,
        key: jax.Array,
        cond: jax.Array | None = None,
        num_steps: int | None = None,
    ) -> jax.Array:
        """Integrate the learned velocity field from z_0 ~ N(0, I) to z_1 using Euler steps."""
        steps = self.num_sample_steps if num_steps is None else num_steps
        dt = 1.0 / steps
        batch_size = z_x.shape[0]

        z = jax.random.normal(
            key, (batch_size, self.latent_dim), dtype=jnp.float32
        )
        ctx_emb = self._encode_context(z_x, cond=cond)

        for i in range(steps):
            t = jnp.full((batch_size, 1), i * dt, dtype=jnp.float32)
            v = self.predict_velocity(z, t, z_x, cond=cond, ctx_emb=ctx_emb)
            z = z + dt * v
        return z


def build_predictor(cfg: JEPAConfig, *, rngs: nnx.Rngs):
    """Instantiate the configured Phase 1 (mlp) or Phase 2 (flow) predictor."""
    if cfg.predictor.kind == "mlp":
        return MLPPredictor.from_config(cfg, rngs=rngs)
    if cfg.predictor.kind == "flow":
        return AdaLNFlowPredictor.from_config(cfg, rngs=rngs)
    raise ValueError(
        f"Unknown predictor kind: {cfg.predictor.kind!r} (expected 'mlp' or 'flow')"
    )


if __name__ == "__main__":
    import optax
    from transformers import AutoTokenizer

    from config import PredictorConfig
    from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
    from losses import combine_jepa_loss

    # 1. Verify AdaLNFlowPredictor standalone on a synthetic Gaussian-to-target flow
    flow_cfg = JEPAConfig(predictor=PredictorConfig(kind="flow"))
    flow_pred = build_predictor(flow_cfg, rngs=nnx.Rngs(0))
    n_flow_params = sum(
        x.size for x in jax.tree.leaves(nnx.state(flow_pred, nnx.Param))
    )
    print(f"AdaLNFlowPredictor params: {n_flow_params:,}")

    # 2. End-to-end GPU smoke test attaching AdaLNFlowPredictor to LanguageJEPAEncoder
    rngs = nnx.Rngs(flow_cfg.seed)
    backbone = load_modernbert_with_lora(
        preset=flow_cfg.encoder.preset,
        rank=flow_cfg.encoder.lora_rank,
    )
    encoder = LanguageJEPAEncoder.from_config(flow_cfg, backbone, rngs=rngs)
    predictor = build_predictor(flow_cfg, rngs=rngs)

    class JointJEPA(nnx.Module):
        def __init__(self, enc, pred):
            self.encoder = enc
            self.predictor = pred

    model = JointJEPA(encoder, predictor)
    optimizer = nnx.Optimizer(model, optax.adamw(1e-4), wrt=nnx.Param)

    tokenizer = AutoTokenizer.from_pretrained(flow_cfg.encoder.tokenizer_name)
    x_texts = [
        "Get all of the patient IDs from the patient table",
        "Count the number of admissions in 2026",
    ]
    y_texts = [
        "SELECT DISTINCT patient_id FROM patients",
        "SELECT COUNT(*) FROM admissions WHERE year = 2026",
    ]

    def encode_batch(texts):
        tok = tokenizer(
            texts,
            padding="max_length",
            max_length=flow_cfg.max_length,
            truncation=True,
            return_tensors="np",
        )
        return (
            jnp.asarray(tok["input_ids"], dtype=jnp.int32),
            jnp.asarray(tok["attention_mask"], dtype=jnp.int32),
        )

    x_ids, x_mask = encode_batch(x_texts)
    y_ids, y_mask = encode_batch(y_texts)

    lora_before = [p[...].copy() for p in model.encoder.lora_params]
    proj_before = model.encoder.fc1.kernel[...].copy()
    pred_before = model.predictor.out_proj.kernel[...].copy()
    frozen_before = model.encoder.frozen_vars[0][...].copy()

    compile_count = [0]

    @nnx.jit
    def train_step(m, opt, step_key, x_tok, x_m, y_tok, y_m):
        compile_count[0] += 1
        key_pred, key_reg = jax.random.split(step_key)

        def loss_fn(mod):
            z_x = mod.encoder(x_tok, x_m, training=False)
            z_y = mod.encoder(y_tok, y_m, training=False)
            p_loss = mod.predictor.loss(
                z_x,
                z_y,
                key_pred,
                cond=None,
                stop_grad_target=flow_cfg.sigreg.stop_grad_target,
            )
            return combine_jepa_loss(p_loss, z_x, z_y, key_reg, flow_cfg.sigreg)

        (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return metrics

    key = jax.random.PRNGKey(flow_cfg.seed)
    m1 = train_step(model, optimizer, jax.random.fold_in(key, 0), x_ids, x_mask, y_ids, y_mask)
    m2 = train_step(model, optimizer, jax.random.fold_in(key, 1), x_ids, x_mask, y_ids, y_mask)

    z_x_eval = model.encoder(x_ids, x_mask, training=False)
    z_sample = model.predictor.sample(z_x_eval, jax.random.PRNGKey(99))

    lora_updated = any(
        bool(not jnp.allclose(b, p[...]))
        for b, p in zip(lora_before, model.encoder.lora_params)
    )
    proj_updated = bool(not jnp.allclose(proj_before, model.encoder.fc1.kernel[...]))
    pred_updated = bool(not jnp.allclose(pred_before, model.predictor.out_proj.kernel[...]))
    frozen_unchanged = bool(jnp.allclose(frozen_before, model.encoder.frozen_vars[0][...]))

    print(
        f"Step 1: total={float(m1['total']):.4f} pred={float(m1['pred']):.4f} sigreg={float(m1['sigreg']):.4f}"
    )
    print(
        f"Step 2: total={float(m2['total']):.4f} pred={float(m2['pred']):.4f} sigreg={float(m2['sigreg']):.4f}"
    )
    print(
        f"Sampled z_y_hat: shape={z_sample.shape}, dtype={z_sample.dtype}, "
        f"has NaNs={bool(jnp.isnan(z_sample).any())}"
    )
    print(f"JIT compile count (expect 1): {compile_count[0]}")
    print(f"LoRA updated:      {lora_updated}")
    print(f"Projector updated: {proj_updated}")
    print(f"Predictor updated: {pred_updated}")
    print(f"Base frozen:       {frozen_unchanged}")
