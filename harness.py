import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request

# Keep JAX from preallocating 75% of VRAM during inference so Ollama can share the 8 GB GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as np
from flax import nnx
from transformers import AutoTokenizer

from config import (
    DataConfig,
    EncoderConfig,
    JEPAConfig,
    PredictorConfig,
    SIGRegConfig,
    SoftPromptConfig,
    TrainConfig,
)
from encoder import LanguageJEPAEncoder, load_modernbert_with_lora
from memory import AgentMemory, format_table, is_read_only_sql
from predictor import build_predictor
from query import config_from_checkpoint, encode_text_list, predict_latents
from soft_prompt import FrozenCausalLMBridge
from train import LanguageJEPA, load_trainable_checkpoint
from train_soft_prompt import load_adapter_checkpoint


_SQL_START_RE = re.compile(
    r"^(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|REPLACE|PRAGMA|EXPLAIN)\b",
    re.IGNORECASE,
)


@dataclass
class ActionCandidate:
    kind: str  # "bash", "sql", "python", or "done"
    text: str  # raw command / SQL / final message (prefix stripped)


@dataclass
class ScoredCandidate:
    rank: int
    kind: str
    text: str
    l2: float
    cos: float
    z_action: np.ndarray | None = None


@dataclass
class CritiqueResult:
    candidates: list[ScoredCandidate]
    spread: float
    margin: float
    confidence: str
    z_x: np.ndarray | None = None
    z_pred: np.ndarray | None = None


def infer_action_kind(raw_text: str, default_kind: str = "bash") -> ActionCandidate:
    """Parse optional 'BASH:' / 'SQL:' / 'DONE:' prefix or infer SQL vs Bash automatically."""
    s = raw_text.strip()
    m = re.match(r"^(BASH|SQL|PYTHON|DONE)\s*:\s*(.*)$", s, re.IGNORECASE)
    if m:
        return ActionCandidate(kind=m.group(1).lower(), text=m.group(2).strip())
    if _SQL_START_RE.match(s):
        return ActionCandidate(kind="sql", text=s)
    kind = "bash" if default_kind == "auto" else default_kind
    return ActionCandidate(kind=kind, text=s)


class JEPACritic:
    """System-2 JEPA World Model / Critic that scores candidate actions in latent space."""

    def __init__(self, checkpoint_path: Path):
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.checkpoint_path = checkpoint_path
        self.cfg = config_from_checkpoint(checkpoint_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.encoder.tokenizer_name)

        rngs = nnx.Rngs(self.cfg.seed)
        backbone = load_modernbert_with_lora(
            self.cfg.encoder.preset, rank=self.cfg.encoder.lora_rank
        )
        self.model = LanguageJEPA(
            LanguageJEPAEncoder.from_config(self.cfg, backbone, rngs=rngs),
            build_predictor(self.cfg, rngs=rngs),
        )
        meta = load_trainable_checkpoint(self.model, checkpoint_path)
        self.epoch = meta.get("epoch") if isinstance(meta, dict) else "?"

    def encode_goal(self, text: str) -> np.ndarray:
        return encode_text_list(
            self.model.encoder,
            self.tokenizer,
            [text],
            max_length=self.cfg.max_length,
            batch_size=1,
        )[0]

    def score_candidates(
        self,
        prompt: str,
        candidates: list[ActionCandidate],
        cond: str | None = None,
        num_samples: int = 8,
        seed: int = 0,
    ) -> CritiqueResult:
        # Deduplicate by (kind, text) while preserving order
        seen: set[tuple[str, str]] = set()
        unique_cands: list[ActionCandidate] = []
        for c in candidates:
            t = c.text.strip()
            if not t:
                continue
            key = (c.kind, t)
            if key not in seen:
                seen.add(key)
                unique_cands.append(ActionCandidate(kind=c.kind, text=t))
        if not unique_cands:
            raise ValueError("No non-empty candidates to score")

        z_x = self.encode_goal(prompt)
        z_hat, spread = predict_latents(
            self.model,
            self.tokenizer,
            self.cfg,
            prompt,
            cond_text=cond,
            num_samples=num_samples,
            seed=seed,
        )

        # Score raw commands/SQL directly in the unified JEPA latent space
        raw_texts = [c.text for c in unique_cands]
        cand_latents = encode_text_list(
            self.model.encoder,
            self.tokenizer,
            raw_texts,
            max_length=self.cfg.max_length,
            batch_size=len(raw_texts),
        )

        diffs = cand_latents - z_hat[None, :]
        l2_dists = np.linalg.norm(diffs, axis=-1)

        z_norm = z_hat / max(float(np.linalg.norm(z_hat)), 1e-8)
        c_norms = cand_latents / np.maximum(
            np.linalg.norm(cand_latents, axis=-1, keepdims=True), 1e-8
        )
        cos_sims = c_norms @ z_norm

        order = np.argsort(l2_dists)
        ranked = [
            ScoredCandidate(
                rank=r,
                kind=unique_cands[int(idx)].kind,
                text=unique_cands[int(idx)].text,
                l2=float(l2_dists[idx]),
                cos=float(cos_sims[idx]),
                z_action=cand_latents[int(idx)],
            )
            for r, idx in enumerate(order, start=1)
        ]

        margin = float(ranked[1].l2 - ranked[0].l2) if len(ranked) > 1 else 0.0
        if spread < 0.42 and margin >= 0.50:
            confidence = "HIGH"
        elif spread < 0.48 and margin >= 0.20:
            confidence = "MEDIUM"
        else:
            confidence = "LOW / UNCERTAIN"

        return CritiqueResult(
            candidates=ranked,
            spread=spread,
            margin=margin,
            confidence=confidence,
            z_x=z_x,
            z_pred=z_hat,
        )


def _build_proposer_prompt(
    goal: str,
    task_type: str,
    k: int,
    schema_summary: str | None = None,
    recalled_memory: list[dict] | None = None,
    step_history: list[dict] | None = None,
) -> str:
    mem_block = ""
    if recalled_memory:
        lines = [
            f"- ({m['action_type']}, ok={m['succeeded']}, surprise={m['surprise_l2']:.1f}) "
            f"{m['goal']} => {m['action_payload']}"
            for m in recalled_memory
        ]
        mem_block = "\nRelevant past transitions from DuckDB memory:\n" + "\n".join(lines) + "\n"

    hist_block = ""
    if step_history:
        parts = []
        for s in step_history:
            out_preview = (s["stdout"] or s["stderr"] or "(no output)").strip()
            if len(out_preview) > 500:
                out_preview = out_preview[:500] + "..."
            parts.append(
                f"Step {s['step']} [{s['kind'].upper()}]: {s['cmd']}\n"
                f"Result (exit={s['exit_code']}):\n{out_preview}"
            )
        hist_block = "\nCompleted steps so far:\n" + "\n\n".join(parts) + "\n"

    schema_block = (
        f"\nAvailable DuckDB memory database schema:\n{schema_summary}\n"
        if schema_summary
        else ""
    )

    if task_type == "auto":
        done_hint = (
            "If the goal is already fully satisfied by the completed steps, "
            "output ONLY: `1. DONE: <short summary>`.\n"
            if step_history
            else ""
        )
        return (
            f"You are a multi-step agent with two native tools:\n"
            f"- `BASH: <single shell command>` for inspecting files, directories, processes, or running scripts.\n"
            f"- `SQL: <single DuckDB SQL statement>` for querying or saving data to your built-in DuckDB memory.\n"
            f"Rules:\n"
            f"1. Take ONE small step at a time (e.g., Step 1: BASH to gather data; Step 2: SQL to save/query it).\n"
            f"2. NEVER invoke `sqlite3` or `duckdb` CLI inside BASH—always use `SQL:` directly.\n"
            f"3. The `transitions` table is auto-logged (read-only). Save new data into `notes` or `CREATE TABLE IF NOT EXISTS` a new table.\n"
            f"4. Use ACTUAL values from `Completed steps so far` in SQL INSERTs—never placeholder strings.\n"
            f"5. Output ONLY a numbered list (1. through {k}.), each line starting with `BASH:` or `SQL:`, with no markdown fences or quotes.\n"
            f"{done_hint}"
            f"Example format:\n"
            f"1. BASH: uname -a\n"
            f"2. SQL: SELECT COUNT(*) FROM notes\n"
            f"{schema_block}{mem_block}{hist_block}\n"
            f"Goal: {goal}"
        )

    type_hint = {
        "bash": "concise single-line POSIX bash commands",
        "sql": "valid single-line DuckDB SQL statements",
        "python": "concise single-line Python expressions or functions",
    }[task_type]
    return (
        f"Provide {k} distinct, valid {type_hint} that accomplish the following request.\n"
        f"Output ONLY a numbered list (1. through {k}.), one command per line, "
        f"with no explanations, no markdown code fences, and no surrounding quotes.\n"
        f"{schema_block if task_type == 'sql' else ''}{hist_block}\n"
        f"Request: {goal}"
    )


def _parse_candidate_list(raw_text: str, default_kind: str = "auto") -> list[ActionCandidate]:
    """Parse numbered lines (or JSON array) into typed ActionCandidates."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:\w+)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    raw_lines: list[str] = []
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            raw_lines = [str(item).strip() for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass

    if not raw_lines:
        for line in cleaned.splitlines():
            line = line.strip()
            if not line or line in {"[", "]"}:
                continue
            line = re.sub(r"^\s*(?:(?:\d+[\.\)]\s*)+|[-*]\s*)", "", line).strip()
            if line.startswith("[") and not line.startswith("[["):
                line = line[1:].strip()
            if line.endswith("],"):
                line = line[:-2].strip()
            elif line.endswith("]") and line.count("[") < line.count("]"):
                line = line[:-1].strip()
            elif line.endswith(",") and line.startswith('"'):
                line = line[:-1].strip()
            if len(line) >= 2 and line[0] == line[-1] and line[0] in {'"', "'", "`"}:
                line = line[1:-1].strip()
            if line:
                raw_lines.append(line)

    return [infer_action_kind(line, default_kind=default_kind) for line in raw_lines]


def propose_ollama(
    prompt: str,
    model: str,
    default_kind: str = "auto",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.7,
) -> list[ActionCandidate]:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {base_url} (is `ollama serve` running?): {e}"
        ) from e
    return _parse_candidate_list(data.get("response", ""), default_kind=default_kind)


def propose_openai_compat(
    prompt: str,
    model: str,
    default_kind: str = "auto",
    base_url: str = "http://localhost:8000/v1",
    api_key: str = "",
    temperature: float = 0.7,
) -> list[ActionCandidate]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return _parse_candidate_list(content, default_kind=default_kind)


class SoftPromptProposer:
    """MVP B decoder bridge: decodes JEPA Flow samples (z_t, z_pred) via frozen Qwen2."""

    def __init__(self, adapter_checkpoint: Path):
        if not adapter_checkpoint.exists():
            raise FileNotFoundError(f"Soft-prompt checkpoint not found: {adapter_checkpoint}")
        with open(adapter_checkpoint, "rb") as f:
            import pickle
            payload = pickle.load(f)

        sp_dict = payload.get("config", {}).get("soft_prompt", {})
        cfg = JEPAConfig(
            latent_dim=payload.get("config", {}).get("latent_dim", 256),
            soft_prompt=SoftPromptConfig(**sp_dict) if sp_dict else SoftPromptConfig(),
        )
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.soft_prompt.llm_tokenizer_name)
        self.bridge = FrozenCausalLMBridge.from_preset(cfg, rngs=nnx.Rngs(cfg.seed))
        self.meta = load_adapter_checkpoint(self.bridge, adapter_checkpoint)

    def propose(
        self,
        critic: JEPACritic,
        goal: str,
        k: int = 3,
        default_kind: str = "auto",
        cond: str | None = None,
        max_new_tokens: int = 48,
        seed: int = 0,
    ) -> list[ActionCandidate]:
        z_t = critic.encode_goal(goal)[None, :]  # (1, D)
        z_t_jax = jax.numpy.asarray(z_t, dtype=jax.numpy.float32)

        z_c_jax = None
        if cond and critic.cfg.predictor.cond_dim > 0:
            c_max = critic.cfg.data.cond_max_length or critic.cfg.max_length
            z_c = encode_text_list(
                critic.model.encoder, critic.tokenizer, [cond], max_length=c_max, batch_size=1
            )
            z_c_jax = jax.numpy.asarray(z_c, dtype=jax.numpy.float32)

        ctx_str = f"Request: {goal.strip()}\nAnswer:\n"
        ctx_ids = jax.numpy.asarray(
            [self.tokenizer.encode(ctx_str, add_special_tokens=False)],
            dtype=jax.numpy.int32,
        )

        base_key = jax.random.PRNGKey(seed)
        cands: list[ActionCandidate] = []
        for i in range(k):
            k_flow, k_gen = jax.random.split(jax.random.fold_in(base_key, i))
            z_pred = critic.model.predictor.sample(z_t_jax, k_flow, cond=z_c_jax)
            temp = 0.0 if i == 0 else 0.4
            gen_ids = self.bridge.generate(
                z_t_jax,
                z_pred,
                ctx_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                temperature=temp,
                key=k_gen,
            )
            text = self.tokenizer.decode(
                np.asarray(gen_ids[0]), skip_special_tokens=True
            ).strip()
            # Keep first non-empty line for clean single-line commands
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            if first_line:
                cands.append(infer_action_kind(first_line, default_kind=default_kind))
        return cands


def print_critique(result: CritiqueResult, num_samples: int, step: int | None = None) -> None:
    step_tag = f"Step {step} | " if step is not None else ""
    print(
        f"\n{step_tag}JEPA Critic Verdict: {result.confidence} | "
        f"Flow spread ({num_samples} samples)={result.spread:.4f} | "
        f"Margin (#2-#1)={result.margin:.2f}"
    )
    print("-" * 72)
    for c in result.candidates:
        display = c.text.replace("\n", "\n   ")
        print(f"#{c.rank} [{c.kind.upper()}]  L2={c.l2:.2f} | Cos={c.cos:.3f}\n   {display}\n")


def _prompt_pick_candidate(result: CritiqueResult) -> tuple[ScoredCandidate | None, bool]:
    """Return (picked_candidate, stop_loop)."""
    try:
        choice = input(
            f"Execute? [y = run #1, 1-{len(result.candidates)} = pick rank, d = done, Enter = skip]: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return None, True

    if choice in {"d", "done", "q", "quit"}:
        return None, True
    if not choice or choice in {"n", "no"}:
        print("Skipped execution.")
        return None, True
    if choice in {"y", "yes"}:
        return result.candidates[0], False
    if choice.isdigit() and 1 <= int(choice) <= len(result.candidates):
        return result.candidates[int(choice) - 1], False
    print("Invalid choice; stopping.")
    return None, True


def execute_action(
    picked: ScoredCandidate,
    memory: AgentMemory | None,
) -> tuple[int, str, str, int]:
    """Execute a Bash or SQL action and return (exit_code, stdout, stderr, latency_ms)."""
    t0 = time.perf_counter()
    if picked.kind == "sql":
        if memory is None:
            err = "DuckDB memory is disabled (--no-db); cannot run SQL."
            print(err)
            return 1, "", err, 0
        rw = "READ" if is_read_only_sql(picked.text) else "WRITE"
        print(f"\n[DuckDB {rw}] {picked.text}")
        try:
            cols, rows, rowcount = memory.execute_sql(picked.text)
            ms = int((time.perf_counter() - t0) * 1000)
            if cols:
                table = format_table(cols, rows)
                print(table)
                return 0, table, "", ms
            msg = f"OK ({rowcount} rows)"
            print(msg)
            return 0, msg, "", ms
        except Exception as e:
            ms = int((time.perf_counter() - t0) * 1000)
            err = f"DuckDB error: {e}"
            print(err)
            return 1, "", err, ms

    if picked.kind == "bash":
        print(f"\n$ {picked.text}")
        proc = subprocess.run(
            picked.text, shell=True, text=True, capture_output=True, timeout=30
        )
        ms = int((time.perf_counter() - t0) * 1000)
        if proc.stdout:
            print(proc.stdout.rstrip())
        if proc.stderr:
            print(f"[stderr]\n{proc.stderr.rstrip()}")
        print(f"[exit code: {proc.returncode} | {ms}ms]")
        return proc.returncode, proc.stdout, proc.stderr, ms

    ms = int((time.perf_counter() - t0) * 1000)
    print(f"\n[{picked.kind.upper()}] {picked.text}")
    return 0, picked.text, "", ms


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Option 1A Agent Harness: Implicit SQL+Bash Proposer + JEPA Flow Critic."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_jepa_mixed_flow.pkl"),
        help="Path to trained JEPA checkpoint",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "openai", "softprompt", "manual"],
        default="ollama",
        help="Candidate proposer backend ('softprompt' uses local JEPA -> Qwen2 adapter)",
    )
    parser.add_argument(
        "--soft-prompt-checkpoint",
        type=Path,
        default=Path("checkpoints/best_soft_prompt_nl2bash_spider.pkl"),
        help="Path to trained JEPASoftPromptAdapter checkpoint (for --backend softprompt)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen2.5-coder:3b",
        help="Proposer LLM model name (for ollama / openai backends)",
    )
    parser.add_argument("--base-url", type=str, default=None, help="Override proposer server URL")
    parser.add_argument("--api-key", type=str, default="", help="Optional API key for openai backend")
    parser.add_argument(
        "--task",
        choices=["auto", "bash", "sql", "python"],
        default="auto",
        help="Action mode: 'auto' lets JEPA + proposer implicitly choose SQL vs Bash",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of candidates to propose per step")
    parser.add_argument("--samples", type=int, default=8, help="Flow Matching ODE samples")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3,
        help="Max multi-step actions per goal (e.g. Bash -> SQL -> Done)",
    )
    parser.add_argument("--prompt", type=str, default=None, help="Single-shot goal")
    parser.add_argument("--cond", type=str, default=None, help="Optional action/cond text")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="Manual candidate list (implies --backend manual)",
    )
    parser.add_argument(
        "--exec",
        dest="allow_exec",
        action="store_true",
        help="Enable interactive confirmation & execution of Bash/SQL actions",
    )
    parser.add_argument("--exec-bash", dest="allow_exec", action="store_true", help="Alias for --exec")
    parser.add_argument("--exec-sql", dest="allow_exec", action="store_true", help="Alias for --exec")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("agent_memory.duckdb"),
        help="Path to embedded DuckDB neuro-symbolic memory database",
    )
    parser.add_argument(
        "--surprise-threshold",
        type=float,
        default=14.0,
        help="L2 surprise threshold triggering System-2 replan warning",
    )
    parser.add_argument("--no-db", action="store_true", help="Disable DuckDB memory")
    args = parser.parse_args()

    if args.candidates is not None:
        args.backend = "manual"

    memory = None if args.no_db else AgentMemory(args.db)
    critic = JEPACritic(args.checkpoint)
    print(
        f"Loaded JEPA Critic: {args.checkpoint} "
        f"(predictor={critic.cfg.predictor.kind}, pooling={critic.cfg.encoder.pooling}, epoch={critic.epoch})"
    )
    sp_proposer = None
    if args.backend == "softprompt":
        sp_proposer = SoftPromptProposer(args.soft_prompt_checkpoint)
        print(
            f"Loaded SoftPrompt Bridge: {args.soft_prompt_checkpoint} "
            f"(llm={sp_proposer.cfg.soft_prompt.llm_preset}, epoch={sp_proposer.meta.get('epoch')})"
        )
    if memory is not None:
        print(f"DuckDB Neuro-Symbolic Memory: {memory.db_path}")

    active_task = args.task

    def run_goal(goal: str, manual_cands: list[str] | None = None) -> None:
        step_history: list[dict] = []
        max_steps = 1 if (manual_cands is not None or not args.allow_exec) else args.max_steps
        episode_id = memory.next_episode_id() if memory is not None else 0

        # Recall top-2 similar transitions + Wilson empirical action priors from DuckDB
        recalled = []
        if memory is not None:
            z_goal = critic.encode_goal(goal)
            recalled = memory.recall_similar(z_goal, top_k=2, min_cos=0.45)
            priors = memory.empirical_action_priors(z_goal, min_cos=0.70)
            if priors:
                summary = " | ".join(
                    f"{p['action_type']}: {p['success_rate']*100:.0f}% "
                    f"(Wilson LB {p['wilson_lb']*100:.0f}%, n={p['n']}, avg_surp={p['avg_surprise']:.1f})"
                    for p in priors
                )
                print(f"[DuckDB Priors] {summary}")

        for step in range(1, max_steps + 1):
            schema_summary = memory.get_schema_summary() if memory is not None else None

            if manual_cands is not None:
                cands = [infer_action_kind(c, default_kind=active_task) for c in manual_cands]
            else:
                proposer_prompt = _build_proposer_prompt(
                    goal,
                    active_task,
                    args.k,
                    schema_summary=schema_summary,
                    recalled_memory=recalled if step == 1 else None,
                    step_history=step_history if step_history else None,
                )
                if args.backend == "ollama":
                    url = args.base_url or "http://localhost:11434"
                    print(
                        f"\n[Step {step}/{max_steps}] Proposing {args.k} {active_task} actions "
                        f"via Ollama ({args.model})..."
                    )
                    cands = propose_ollama(
                        proposer_prompt, args.model, default_kind=active_task, base_url=url
                    )
                elif args.backend == "openai":
                    url = args.base_url or "http://localhost:8000/v1"
                    print(
                        f"\n[Step {step}/{max_steps}] Proposing {args.k} {active_task} actions "
                        f"via OpenAI-compat ({args.model})..."
                    )
                    cands = propose_openai_compat(
                        proposer_prompt,
                        args.model,
                        default_kind=active_task,
                        base_url=url,
                        api_key=args.api_key,
                    )
                elif args.backend == "softprompt":
                    assert sp_proposer is not None
                    print(
                        f"\n[Step {step}/{max_steps}] Decoding {args.k} candidates via "
                        f"JEPA SoftPrompt Bridge ({sp_proposer.cfg.soft_prompt.llm_preset})..."
                    )
                    cands = sp_proposer.propose(
                        critic,
                        goal if step == 1 else f"{goal} (after step {step - 1})",
                        k=args.k,
                        default_kind=active_task,
                        cond=args.cond,
                        seed=step * 17,
                    )
                else:
                    raise ValueError("Provide --candidates when using --backend manual")

            done_cands = [c for c in cands if c.kind == "done"]
            action_cands = [c for c in cands if c.kind != "done"]
            if step > 1 and done_cands and not action_cands:
                print(f"\n[DONE] {done_cands[0].text}")
                break
            if not action_cands:
                print("No executable actions proposed; stopping.")
                break

            jepa_query = goal if step == 1 else f"{goal} (after step {step - 1})"
            result = critic.score_candidates(
                jepa_query, action_cands, cond=args.cond, num_samples=args.samples
            )
            print_critique(result, args.samples, step=step if max_steps > 1 else None)
            if done_cands:
                print(f"(Proposer also suggested DONE: {done_cands[0].text} — press 'd' to finish)")

            picked = result.candidates[0]
            exit_code: int | None = None
            stdout = ""
            stderr = ""
            latency_ms = 0
            stop_loop = not args.allow_exec

            if args.allow_exec:
                chosen, stop_loop = _prompt_pick_candidate(result)
                if chosen is not None:
                    picked = chosen
                    exit_code, stdout, stderr, latency_ms = execute_action(picked, memory)
                else:
                    break

            if memory is not None:
                # Encode post-action observation into z_next and measure prediction surprise
                obs_text = (stdout or stderr).strip() or picked.text
                z_next = critic.encode_goal(obs_text)
                succeeded = (exit_code == 0) if exit_code is not None else True
                err_code = None if succeeded else f"EXIT_{exit_code}"
                assert result.z_x is not None and result.z_pred is not None
                z_act = (
                    picked.z_action
                    if picked.z_action is not None
                    else critic.encode_goal(picked.text)
                )

                # Compute rolling drift Z-score BEFORE inserting current transition
                drift_z, _, _, n_hist = memory.surprise_drift_zscore(
                    picked.kind,
                    float(np.linalg.norm(z_next - result.z_pred)),
                )
                tid, surp_l2, cos_err = memory.log_transition(
                    episode_id=episode_id,
                    step_idx=step,
                    domain=active_task,
                    goal=goal,
                    state_summary=jepa_query,
                    action_type=picked.kind,
                    action_payload=picked.text,
                    z_state=result.z_x,
                    z_action=z_act,
                    z_pred=result.z_pred,
                    z_next=z_next,
                    flow_spread=result.spread,
                    margin=result.margin,
                    confidence=result.confidence,
                    succeeded=succeeded,
                    exit_code=exit_code,
                    error_code=err_code,
                    stdout=stdout,
                    stderr=stderr,
                    latency_ms=latency_ms,
                )
                drift_str = f"drift_z={drift_z:+.2f} (n={n_hist})" if drift_z is not None else "drift_z=n/a"
                print(
                    f"[Transition #{tid} ({picked.kind.upper()}) | "
                    f"surprise_l2={surp_l2:.2f} | cos_err={cos_err:.3f} | {drift_str}]"
                )
                if not succeeded or surp_l2 >= args.surprise_threshold or (drift_z is not None and drift_z >= 2.0):
                    print("  ! HIGH SURPRISE / FAILURE -> System-2 replanning triggered for next step.")

            step_history.append(
                {
                    "step": step,
                    "kind": picked.kind,
                    "cmd": picked.text,
                    "exit_code": exit_code,
                    "stdout": stdout,
                    "stderr": stderr,
                }
            )
            if stop_loop:
                break

    try:
        if args.prompt is not None:
            run_goal(args.prompt, manual_cands=args.candidates)
            return

        print(
            f"Interactive Option 1A Harness (proposer={args.backend}:{args.model}, "
            f"task={active_task}, max_steps={args.max_steps}).\n"
            f"Commands: ':auto' | ':bash' | ':sql' | ':schema' | ':stats' | "
            f"':recall <text>' | ':export-replay [path]' | 'q'"
        )
        while True:
            try:
                goal = input(f"\n[{active_task}] goal > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not goal:
                continue
            if goal.lower() in {"q", "quit", "exit"}:
                break
            if goal in {":auto", ":bash", ":sql", ":python"}:
                active_task = goal[1:]
                print(f"Switched task mode -> {active_task}")
                continue
            if goal == ":schema":
                print(memory.get_schema_summary() if memory else "DuckDB memory disabled.")
                continue
            if goal == ":stats":
                if not memory:
                    print("DuckDB memory disabled.")
                    continue
                cols, rows = memory.get_summary_stats()
                print(format_table(cols, rows))
                continue
            if goal.startswith(":export-replay"):
                if not memory:
                    print("DuckDB memory disabled.")
                    continue
                out_arg = goal[len(":export-replay") :].strip()
                out_path = Path(out_arg) if out_arg else Path("replay_high_surprise.parquet")
                n_exp = memory.export_high_surprise_replay(out_path)
                print(f"Exported {n_exp} high-surprise transitions -> {out_path}")
                continue
            if goal.startswith(":recall"):
                q_text = goal[len(":recall") :].strip()
                if not memory or not q_text:
                    print("Usage: :recall <query text>")
                    continue
                z_q = critic.encode_goal(q_text)
                hits = memory.recall_similar(z_q, top_k=5)
                if not hits:
                    print("(no transitions logged yet)")
                for h in hits:
                    print(
                        f"#{h['id']} [{h['action_type']}] cos={h['cos']:.3f} ok={h['succeeded']} "
                        f"surp={h['surprise_l2']:.2f} | {h['goal']}\n   -> {h['action_payload']}"
                    )
                continue
            run_goal(goal)
    finally:
        if memory is not None:
            memory.close()


if __name__ == "__main__":
    main()
