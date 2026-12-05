# Project: Language JEPA (ModernBERT + Flax NNX + SIGReg)

**NOTE:** The user wants an active involvement in this project, and does not want the agent to go off and do everything. Therefore, you **must** actively involve the user in key decisions, and - where appropriate - explain coding, programming, and architectural design choices.

## Environment & Tooling
- **Working directory:** `/home/archibald/goyff/`
- **Virtual environment:** Always run Python commands using `.venv/bin/python` (do not use system Python).
- **Hardware:** Local NVIDIA RTX 4070 Laptop GPU (8 GB VRAM) on Arch Linux. Keep batch sizes, LoRA rank, and sequence lengths memory-aware.
- **Core stack:** JAX (`KERAS_BACKEND="jax"`), Keras 3 + KerasHub (`ModernBertBackbone`), Flax NNX, Optax, and Hugging Face `datasets` / `transformers`.
## Architecture & Design Decisions
- **Backbone:** `keras_hub.models.ModernBertBackbone.from_preset("modern_bert_large_en")` (`hidden_dim = 1024`) bridged into Flax NNX via `stateless_call`.:> [!WARNING]
> 
- **Precision & Attention:** Always set `keras.config.set_dtype_policy("mixed_bfloat16")` (never pure `float16`) and override `jax.nn.dot_product_attention` to enforce `implementation="xla"` so cuDNN fused attention does not fail on ModernBERT's `(B, 1, 1, L)` broadcast mask.
- **Adapter strategy:** Use LoRA (`backbone.enable_lora(rank=32, target_layer_names=...)` discovering all `Dense` and `EinsumDense` layers) rather than full backbone fine-tuning. Wrap `lora_params` and `frozen_vars` in `nnx.List` and read values via `[...]` (not deprecated `.value`).
- **Projector head:** Upcast backbone hidden states to `float32` before masked mean pooling and the 2-layer MLP projector (`Linear(1024, 2048, use_bias=False) -> LayerNorm -> GELU -> Linear(2048, 256)`).
- **Anti-collapse & target objective:** Use **SIGReg** (isotropic Gaussian regularization) on `float32` latents—**do not** use an EMA target encoder and **do not** add a trailing `LayerNorm` or L2 normalization after the final projector layer.
- **Predictor & decoder scope:**
  - Phase 1 predictor is a deterministic MLP (`(z_x, cond) -> z_y_hat`) kept behind a clean interface for later replacement with an AdaLN-MLP Conditional Flow Matching / DDIM predictor.
  - **No text decoder** during JEPA training. Evaluate representations via latent retrieval (`Recall@1`, `Recall@5` against a frozen baseline) and embedding singular-value / effective-rank checks.
- **PoC dataset:** `xlangai/spider` (natural-language question to SQL query) with fixed-length padding (`padding="max_length"`) to prevent `jax.jit` recompilation.

## Coding & Execution Standards
- Write clean, modular, first-principles JAX/Flax NNX code without unnecessary abstraction layers or boilerplate.
- Keep loss functions and numerical stability checks (e.g., characteristic function / covariance terms in SIGReg) strictly in `float32`.
- Before finishing any change to model or training code, run a fast smoke test on dummy or 1-batch Spider data verifying: (1) `@nnx.jit` compilation without shape-induced recompiles, (2) zero NaNs, and (3) gradient updates to LoRA/projector/predictor while `frozen_vars` remain unchanged.
