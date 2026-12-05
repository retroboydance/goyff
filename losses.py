import jax
import jax.numpy as jnp

from config import SIGRegConfig


def sigreg_loss(
    x: jax.Array,
    key: jax.Array,
    num_slices: int = 256,
    num_knots: int = 17,
    t_max: float = 5.0,
) -> jax.Array:
    """Sketched Isotropic Gaussian Regularization (Epps-Pulley statistic).

    Projects batch latents x of shape (N, D) onto `num_slices` random unit
    directions in R^D and measures the weighted L2 distance between each
    1D empirical characteristic function and the standard normal CF
    phi(t) = exp(-0.5 * t^2), strictly in float32.
    """
    x = x.astype(jnp.float32)
    n, d = x.shape

    # Sample random unit-norm projection vectors A of shape (D, M)
    proj = jax.random.normal(key, (d, num_slices), dtype=jnp.float32)
    proj = proj / jnp.maximum(jnp.linalg.norm(proj, axis=0, keepdims=True), 1e-12)

    # Integration grid and theoretical N(0, 1) CF / Gaussian window
    t = jnp.linspace(-t_max, t_max, num_knots, dtype=jnp.float32)
    exp_f = jnp.exp(-0.5 * t**2)

    # Pure float32 Euler form of |mean(exp(i * x_t)) - exp_f|^2 * exp_f
    x_t = (x @ proj)[..., None] * t  # (N, M, T)
    ecf_real = jnp.mean(jnp.cos(x_t), axis=0)  # (M, T)
    ecf_imag = jnp.mean(jnp.sin(x_t), axis=0)  # (M, T)
    err = ((ecf_real - exp_f) ** 2 + ecf_imag**2) * exp_f

    # Trapezoidal integration over t, scaled by batch size N, averaged over slices
    stat = jnp.trapezoid(err, t, axis=1) * n
    return jnp.mean(stat)


def combine_jepa_loss(
    pred_loss: jax.Array,
    z_x: jax.Array,
    z_y: jax.Array,
    key: jax.Array,
    cfg: SIGRegConfig,
    z_c: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Combine any predictor loss (MSE or Flow Matching) with separate SIGReg on z_x, z_y (and optional z_c)."""
    pred_loss = pred_loss.astype(jnp.float32)
    z_x = z_x.astype(jnp.float32)
    z_y = z_y.astype(jnp.float32)

    if z_c is not None:
        key_x, key_y, key_c = jax.random.split(key, 3)
    else:
        key_x, key_y = jax.random.split(key, 2)
        key_c = None

    reg_x = sigreg_loss(
        z_x,
        key_x,
        num_slices=cfg.num_slices,
        num_knots=cfg.num_knots,
        t_max=cfg.t_max,
    )
    reg_y = sigreg_loss(
        z_y,
        key_y,
        num_slices=cfg.num_slices,
        num_knots=cfg.num_knots,
        t_max=cfg.t_max,
    )
    if z_c is not None and key_c is not None:
        reg_c = sigreg_loss(
            z_c.astype(jnp.float32),
            key_c,
            num_slices=cfg.num_slices,
            num_knots=cfg.num_knots,
            t_max=cfg.t_max,
        )
        reg_loss = (reg_x + reg_y + reg_c) / 3.0
    else:
        reg_loss = 0.5 * (reg_x + reg_y)

    total = (1.0 - cfg.lambd) * pred_loss + cfg.lambd * reg_loss
    metrics = {
        "total": total,
        "pred": pred_loss,
        "sigreg": reg_loss,
        "sigreg_x": reg_x,
        "sigreg_y": reg_y,
    }
    return total, metrics


def jepa_loss(
    z_x: jax.Array,
    z_y: jax.Array,
    z_y_hat: jax.Array,
    key: jax.Array,
    cfg: SIGRegConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Combined Language JEPA objective for deterministic predictors (MSE + SIGReg)."""
    z_y = z_y.astype(jnp.float32)
    z_y_hat = z_y_hat.astype(jnp.float32)
    target = jax.lax.stop_gradient(z_y) if cfg.stop_grad_target else z_y
    pred_loss = jnp.mean((z_y_hat - target) ** 2)
    return combine_jepa_loss(pred_loss, z_x, z_y, key, cfg)


if __name__ == "__main__":
    import optax
    from flax import nnx
    from transformers import AutoTokenizer

    from config import JEPAConfig
    from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
    from predictor import MLPPredictor

    cfg = JEPAConfig()
    key = jax.random.PRNGKey(cfg.seed)

    # 1. Sanity-check SIGReg behavior: N(0, I) vs collapsed vs complex reference
    k1, k2 = jax.random.split(key)
    z_gauss = jax.random.normal(k1, (64, cfg.latent_dim), dtype=jnp.float32)
    z_collapsed = jnp.ones((64, cfg.latent_dim), dtype=jnp.float32) * 0.1

    s_gauss = sigreg_loss(
        z_gauss, k2, cfg.sigreg.num_slices, cfg.sigreg.num_knots, cfg.sigreg.t_max
    )
    s_collapsed = sigreg_loss(
        z_collapsed, k2, cfg.sigreg.num_slices, cfg.sigreg.num_knots, cfg.sigreg.t_max
    )

    # Check exact equivalence against complex64 formula
    proj = jax.random.normal(k2, (cfg.latent_dim, cfg.sigreg.num_slices), dtype=jnp.float32)
    proj = proj / jnp.maximum(jnp.linalg.norm(proj, axis=0, keepdims=True), 1e-12)
    t = jnp.linspace(-cfg.sigreg.t_max, cfg.sigreg.t_max, cfg.sigreg.num_knots, dtype=jnp.float32)
    exp_f = jnp.exp(-0.5 * t**2)
    ecf_c = jnp.mean(jnp.exp(1j * ((z_gauss @ proj)[..., None] * t)), axis=0)
    s_complex = jnp.mean(
        jnp.trapezoid((jnp.abs(ecf_c - exp_f) ** 2) * exp_f, t, axis=1) * z_gauss.shape[0]
    )

    print(f"SIGReg N(0, I) loss:     {float(s_gauss):.4f}")
    print(f"SIGReg collapsed loss:   {float(s_collapsed):.4f}")
    print(f"Max diff vs complex ref: {float(jnp.abs(s_gauss - s_complex)):.2e}")

    # 2. End-to-end JIT smoke test with encoder + predictor + jepa_loss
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

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.tokenizer_name)
    x_texts = [
        "Get all of the patient IDs from the patient table",
        "Count the number of admissions in 2026",
        "List the names of all doctors in cardiology",
        "Find the average age of patients admitted in May",
    ]
    y_texts = [
        "SELECT DISTINCT patient_id FROM patients",
        "SELECT COUNT(*) FROM admissions WHERE year = 2026",
        "SELECT name FROM doctors WHERE department = 'cardiology'",
        "SELECT AVG(age) FROM patients WHERE month = 'May'",
    ]

    def encode_batch(texts):
        tok = tokenizer(
            texts,
            padding="max_length",
            max_length=cfg.max_length,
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

        def loss_fn(mod):
            z_x = mod.encoder(x_tok, x_m, training=False)
            z_y = mod.encoder(y_tok, y_m, training=False)
            z_y_hat = mod.predictor(z_x, cond=None)
            return jepa_loss(z_x, z_y, z_y_hat, step_key, cfg.sigreg)

        (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return metrics

    m1 = train_step(model, optimizer, jax.random.fold_in(key, 0), x_ids, x_mask, y_ids, y_mask)
    m2 = train_step(model, optimizer, jax.random.fold_in(key, 1), x_ids, x_mask, y_ids, y_mask)

    has_nans = any(bool(jnp.isnan(v)) for v in m2.values())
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
    print(f"Has NaNs:          {has_nans}")
    print(f"JIT compile count: {compile_count[0]}")
    print(f"LoRA updated:      {lora_updated}")
    print(f"Projector updated: {proj_updated}")
    print(f"Predictor updated: {pred_updated}")
    print(f"Base frozen:       {frozen_unchanged}")
