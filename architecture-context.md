# Language JEPA Agentic Harness: Architecture & Implementation Spec

## 1. Core Paradigm: JEPA as Executive Controller, LLM as Stateless Tool

Standard agent harnesses force deliberation and verbalization into the same autoregressive bottleneck, polluting context windows and coupling planning to token-by-token generation. This architecture inverts control:

* **Executive Controller (JEPA Brain):** Maintains persistent latent state $z_t \in \mathbb{R}^{256}$, simulates candidate action trajectories in parallel via `jax.vmap` (Model Predictive Control / CEM), scores futures against goal manifolds and safety/value probes, and manages memory.
* **Stateless Peripheral Tools:** The JEPA routes work across deterministic APIs, sandboxes (SQLite/DuckDB, Lean 4, Python, Playwright ARIA trees), and a **frozen causal LLM**. The LLM has no persistent memory or loop autonomy; it is invoked strictly as a syntax compiler (`(z_t, z_target) + raw_schema -> SQL/code`), unstructured text normalizer, or final output verbalizer.
* **Surprise-Gated Execution:** After executing action $a_t^*$, the encoder maps observation $S_{t+1} \to z_{t+1}$ and computes prediction surprise:
  $$\text{Surprise}_t = \Vert{}z_{t+1} - \hat{z}_{t+1}\Vert{}_2$$
  Low surprise allows fast cached plan execution (System 1); high surprise ($\ge \tau$) halts execution, logs the transition for replay, and triggers full latent re-planning (System 2).

```text
Environment (S_t, S_{t+1})
      │
      ▼
┌────────────────────────────────────────────────────────┐
│                     JEPA "Brain"                       │
│  ModernBERT + SIGReg (z_t) ──► World Model P_φ(z_t, a) │
│             │                             │            │
│             ▼                             ▼            │
│      DuckDB Stats Engine ◄──► Value / Energy Planner   │
└─────────────────────────────┬──────────────────────────┘
                              │ (Action Type + Latent Intent a_t*)
                              ▼
                     ┌─────────────────┐
                     │   Tool Router   │
                     └──┬──────┬─────┬─┘
                        │      │     │
                        ▼      ▼     ▼
                 [Direct APIs] [Sandbox] [Frozen Causal LLM]
                 (DuckDB, UI)  (Lean,Py)  (Soft-Prompt Bridge)
```
```


2. Soft-Prompt Bridge (JEPA Latents $\to$ Frozen Causal LM)When the JEPA requires open-ended code, SQL, or text synthesis, a lightweight Flax NNX adapter projects a continuous latent transition $(z_t, z_{\text{target}})$ into $K$ virtual prefix embeddings ($K \in [4, 8]$) prepended to a small frozen causal LM (e.g., Gemma-3-1B or Qwen-1.5B).Critical Design RequirementsGradient Isolation: Apply jax.lax.stop_gradient to $z_t$ and $z_{\text{target}}$ so causal LM token cross-entropy never distorts the SIGReg latent manifold.Explicit Transition Delta Features: Concatenate [z_t, z_target, z_target - z_t] ($\mathbb{R}^{3D}$) so the adapter isolates what changed rather than wasting capacity learning vector subtraction.Embedding-Norm Calibration: Frozen causal LM attention layers expect token vectors matching their pre-trained embedding RMS ($\approx 0.02\text{--}0.15$). Normalize the adapter output with LayerNorm(use_bias=False) and multiply by the frozen token embedding table's empirical RMS.Symbolic Grounding: Pass exact identifiers (table/column names, file paths, variable names) as raw text in context_ids alongside the $K$ soft prefix tokens; reserve the soft prompt for structural/logical intent.

```

class JEPASoftPromptAdapter(nnx.Module):
    def __init__(
        self,
        jepa_dim: int = 256,
        llm_dim: int = 1536,
        num_prefix_tokens: int = 8,
        hidden_dim: int = 1024,
        target_embed_rms: float = 0.04,
        *,
        rngs: nnx.Rngs,
    ):
        self.num_prefix_tokens = num_prefix_tokens
        self.llm_dim = llm_dim
        self.target_embed_rms = target_embed_rms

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
```
```

3. Neuro-Symbolic Statistics Engine (Embedded DuckDB)

Continuous vectors excel at semantic similarity but fail at exact counting, base-rate estimation, and longitudinal drift detection. Pairing the JEPA with an embedded DuckDB instance gives the agent an auditable, frequentist statistics engine over its own episodic history.
Episodic Memory Schema (FLOAT[256])

Using fixed-size FLOAT[256] columns enables SIMD-accelerated array_cosine_similarity directly inside SQL aggregations:
```
```
```
```

CREATE TABLE IF NOT EXISTS transitions (
    transition_id   BIGINT PRIMARY KEY,
    episode_id      BIGINT NOT NULL,
    step_idx        INTEGER NOT NULL,
    ts              TIMESTAMP DEFAULT current_timestamp,
    domain          VARCHAR NOT NULL,        -- 'spider', 'gsm8k', 'leandojo', 'natural_reasoning', 'code'
    state_summary   VARCHAR,
    action_type     VARCHAR NOT NULL,        -- 'SQL_EXEC', 'LEAN_TACTIC', 'LLM_SYNTH', 'QUERY_MEMORY'
    action_payload  VARCHAR,
    z_state         FLOAT[256] NOT NULL,
    z_action        FLOAT[256] NOT NULL,
    z_pred          FLOAT[256] NOT NULL,
    z_next          FLOAT[256] NOT NULL,
    surprise_l2     DOUBLE NOT NULL,         -- ||z_next - z_pred||_2 (catches norm + direction shifts)
    cosine_error    DOUBLE NOT NULL,         -- 1.0 - cos(z_next, z_pred)
    succeeded       BOOLEAN NOT NULL,
    error_code      VARCHAR,
    latency_ms      INTEGER
);

Runtime Epistemic CapabilitiesLatent-Neighborhood Empirical Priors: Slice historical transitions where array_cosine_similarity(z_state, $current_z) >= 0.80 and rank candidate action_types by the 95% Wilson score lower bound of succeeded (avoiding small-sample overconfidence).Counterfactual Risk Probing: Before invoking an expensive or risky action (LLM_SYNTH or external API), query the top-$k$ nearest (z_state, z_action) pairs to inspect historical error_code distributions.Rolling Drift Detection: Compute rolling Z-scores of recent surprise_l2 against each (domain, action_type) baseline (stddev_samp). Spikes automatically switch the planner from System 1 to System 2 or flag the domain for replay updates.Zero-Copy Stratified Replay: Export the top 20% highest-surprise transitions per domain via percent_rank() to Parquet / .fetchnumpy() for overnight LoRA and predictor fine-tuning.4. Backbone, Training Mixture & Hardware ConstraintsRuntime & Hardware: /home/liverpool/Archie/bert (.venv/bin/python), JAX + Flax NNX + Optax on Arch Linux, NVIDIA RTX 4070 (8 GB VRAM). Enforce fixed sequence length (max_length=256) to prevent XLA recompilation and OOMs.Encoder & Anti-Collapse: ModernBertBackbone.from_preset("modern_bert_large_en") (in_dim=1024) in mixed_bfloat16 with XLA dot_product_attention override, LoRA adapters on all Dense/EinsumDense layers, float32 masked mean pooling, and 2-layer MLP projector (1024 -> 2048 -> 256) regularized with SIGReg (no EMA target encoder, no trailing normalization).Unified Action-Conditioned Interface (state, action) -> next_state:40% facebook/natural_reasoning (streamed): Filtered to long-form reference_answer rows and Step $2 \dots N$ splits of Llama-3.3-70B traces (Step 1 stripped to prevent prompt-restatement shortcuts). Anchors general SIGReg geometry.25% LeanDojo: Explicit (state_before, tactic, state_after) triples only (do not assume consecutive trace rows are linear). Evaluate with same-theorem hard negatives to verify tactic conditioning.20% Spider + bigcode/commitpackft (Python): Grounding for relational SQL and action-conditioned code edits (old_contents + commit_msg -> new_contents).15% GSM8K: Multi-step quantitative reasoning transitions.
