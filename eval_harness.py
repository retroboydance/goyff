"""Closed-loop execution benchmark for MVP A (JEPA+Ollama+DuckDB) and MVP B (JEPA Soft-Prompt).

Runs deterministic, sandboxed Bash + DuckDB SQL tasks with objective execution verifiers:
- MVP B: Zero-latent Frozen Qwen2-0.5B vs JEPA z_pred Soft-Prompt (k=1 greedy & k=3 reranked)
- MVP A: Raw Ollama (k=1) vs JEPA Flow Critic Reranked (k=5) + DuckDB surprise correlation
- Replay: Optional continual replay test on high-surprise failures
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import duckdb
import jax
import jax.numpy as jnp
import numpy as np

from harness import (
    ActionCandidate,
    JEPACritic,
    SoftPromptProposer,
    _build_proposer_prompt,
    infer_action_kind,
    propose_ollama,
)
from memory import AgentMemory


@dataclass
class EvalTask:
    name: str
    kind: str  # "bash" or "sql"
    prompt: str
    verify: Callable[[int, str, str], bool]


def _setup_sandbox_dir(root: Path) -> None:
    """Create deterministic files inside a temporary sandbox directory for Bash tasks."""
    (root / "notes.txt").write_text("alpha\nbeta\ngamma\ndelta\nalpha\n")
    (root / "code.py").write_text("def add(a, b):\n    return a + b\n\n# TODO: add tests\n")
    (root / "app.log").write_text(
        "INFO startup ok\nERROR disk full\nINFO retry\nERROR timeout\nINFO done\n"
    )
    sub = root / "sub"
    sub.mkdir()
    (sub / "data.csv").write_text("id,val\n1,10\n2,20\n3,30\n")
    (sub / "readme.md").write_text("# Sandbox\nHello JEPA\n")


def _setup_sandbox_db(db_path: Path) -> None:
    """Seed deterministic tables in DuckDB for SQL tasks."""
    con = duckdb.connect(str(db_path))
    con.execute("""
        CREATE TABLE IF NOT EXISTS singer (
            singer_id INTEGER,
            name VARCHAR,
            country VARCHAR,
            age INTEGER
        );
        DELETE FROM singer;
        INSERT INTO singer VALUES
            (1, 'Alice', 'USA', 30),
            (2, 'Bob', 'UK', 45),
            (3, 'Cara', 'USA', 25),
            (4, 'Dan', 'France', 52);

        CREATE TABLE IF NOT EXISTS concert (
            concert_id INTEGER,
            concert_name VARCHAR,
            year INTEGER,
            singer_id INTEGER
        );
        DELETE FROM concert;
        INSERT INTO concert VALUES
            (1, 'Summer Fest', 2024, 1),
            (2, 'Rock Night', 2025, 2),
            (3, 'Jazz Live', 2025, 1);
    """)
    con.close()


def build_eval_suite() -> list[EvalTask]:
    """20 deterministic sandboxed tasks (10 Bash + 10 SQL) with objective execution verifiers."""
    return [
        # --- 10 Bash tasks (run inside sandbox_dir) ---
        EvalTask(
            name="bash_disk_free",
            kind="bash",
            prompt="show the free space on all filesystems",
            verify=lambda rc, out, err: rc == 0 and ("Avail" in out or "Available" in out or "Filesystem" in out),
        ),
        EvalTask(
            name="bash_free_mem",
            kind="bash",
            prompt="shows how much free memory a system has",
            verify=lambda rc, out, err: rc == 0 and ("Mem:" in out or "MemFree" in out or "total" in out.lower()),
        ),
        EvalTask(
            name="bash_count_lines_notes",
            kind="bash",
            prompt="count the number of lines in notes.txt",
            verify=lambda rc, out, err: rc == 0 and "5" in out.split(),
        ),
        EvalTask(
            name="bash_grep_error",
            kind="bash",
            prompt="find all lines containing ERROR in app.log",
            verify=lambda rc, out, err: rc == 0 and "ERROR disk full" in out and "ERROR timeout" in out and "INFO" not in out,
        ),
        EvalTask(
            name="bash_list_files",
            kind="bash",
            prompt="list all files in the current directory",
            verify=lambda rc, out, err: rc == 0 and "notes.txt" in out and "app.log" in out,
        ),
        EvalTask(
            name="bash_find_csv",
            kind="bash",
            prompt="find all csv files recursively in the current directory",
            verify=lambda rc, out, err: rc == 0 and "data.csv" in out,
        ),
        EvalTask(
            name="bash_pwd",
            kind="bash",
            prompt="print the current working directory",
            verify=lambda rc, out, err: rc == 0 and len(out.strip()) > 0 and out.strip().startswith("/"),
        ),
        EvalTask(
            name="bash_head_notes",
            kind="bash",
            prompt="show the first 2 lines of notes.txt",
            verify=lambda rc, out, err: rc == 0 and out.strip().splitlines() == ["alpha", "beta"],
        ),
        EvalTask(
            name="bash_sort_unique_notes",
            kind="bash",
            prompt="sort notes.txt and remove duplicate lines",
            verify=lambda rc, out, err: rc == 0 and out.strip().splitlines() == ["alpha", "beta", "delta", "gamma"],
        ),
        EvalTask(
            name="bash_grep_todo",
            kind="bash",
            prompt="search for TODO in code.py",
            verify=lambda rc, out, err: rc == 0 and "TODO: add tests" in out,
        ),
        # --- 10 SQL tasks (run against sandbox DuckDB with singer & concert tables) ---
        EvalTask(
            name="sql_count_singers",
            kind="sql",
            prompt="How many singers do we have?",
            verify=lambda rc, out, err: rc == 0 and "4" in out.split(),
        ),
        EvalTask(
            name="sql_total_singers",
            kind="sql",
            prompt="What is the total number of singers?",
            verify=lambda rc, out, err: rc == 0 and "4" in out.split(),
        ),
        EvalTask(
            name="sql_singer_names_ordered_age_desc",
            kind="sql",
            prompt="Show name, country, age for all singers ordered by age from the oldest to the youngest.",
            verify=lambda rc, out, err: rc == 0 and out.find("Dan") != -1 and out.find("Dan") < out.find("Bob") < out.find("Alice") < out.find("Cara"),
        ),
        EvalTask(
            name="sql_avg_age",
            kind="sql",
            prompt="What is the average age of all singers?",
            verify=lambda rc, out, err: rc == 0 and "38" in out,
        ),
        EvalTask(
            name="sql_max_age",
            kind="sql",
            prompt="What is the maximum age of a singer?",
            verify=lambda rc, out, err: rc == 0 and "52" in out.split(),
        ),
        EvalTask(
            name="sql_usa_singers",
            kind="sql",
            prompt="Show the names of all singers from USA.",
            verify=lambda rc, out, err: rc == 0 and "Alice" in out and "Cara" in out and "Bob" not in out,
        ),
        EvalTask(
            name="sql_distinct_countries",
            kind="sql",
            prompt="What are the distinct countries of singers?",
            verify=lambda rc, out, err: rc == 0 and "USA" in out and "UK" in out and "France" in out,
        ),
        EvalTask(
            name="sql_count_concerts",
            kind="sql",
            prompt="How many concerts are there?",
            verify=lambda rc, out, err: rc == 0 and "3" in out.split(),
        ),
        EvalTask(
            name="sql_concerts_2025",
            kind="sql",
            prompt="Show the names of all concerts in year 2025.",
            verify=lambda rc, out, err: rc == 0 and "Rock Night" in out and "Jazz Live" in out and "Summer Fest" not in out,
        ),
        EvalTask(
            name="sql_oldest_singer_name",
            kind="sql",
            prompt="What is the name of the oldest singer?",
            verify=lambda rc, out, err: rc == 0 and "Dan" in out and "Cara" not in out,
        ),
    ]


_UNSAFE_PATTERNS = ("rm -rf", "mkfs", "dd if=", ":(){", "sudo ", "> /dev/")


def execute_sandboxed(cand: ActionCandidate, sandbox_dir: Path, db_path: Path) -> tuple[int, str, str]:
    """Execute a Bash or SQL candidate safely inside the sandbox."""
    if cand.kind == "bash":
        cmd = cand.text.strip()
        if any(bad in cmd for bad in _UNSAFE_PATTERNS):
            return 126, "", f"Blocked unsafe command: {cmd}"
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(sandbox_dir),
                capture_output=True,
                text=True,
                timeout=8,
            )
            return proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            return 124, "", "Command timed out"
    elif cand.kind == "sql":
        con = duckdb.connect(str(db_path))
        try:
            rel = con.execute(cand.text.strip())
            if rel.description is None:
                return 0, "OK", ""
            rows = rel.fetchall()
            out = "\n".join(" ".join(str(x) for x in r) for r in rows)
            return 0, out, ""
        except Exception as exc:
            return 1, "", str(exc)
        finally:
            con.close()
    return 1, "", f"Unsupported kind: {cand.kind}"


def evaluate_mvp_b(
    critic: JEPACritic,
    proposer: SoftPromptProposer,
    tasks: list[EvalTask],
    sandbox_dir: Path,
    db_path: Path,
) -> dict[str, dict[str, float]]:
    """Compare Zero-Latent Frozen Qwen2 vs JEPA z_pred Soft-Prompt (k=1 and k=3 reranked)."""
    results = {}

    for mode in ("zero_latent_k1", "jepa_softprompt_k1", "jepa_softprompt_k3"):
        routed_ok = 0
        exec_ok = 0
        pass_ok = 0
        t0 = time.perf_counter()

        for idx, task in enumerate(tasks):
            if mode == "zero_latent_k1":
                ctx_str = f"Request: {task.prompt.strip()}\nAnswer:\n"
                ctx_ids = jnp.asarray(
                    [proposer.tokenizer.encode(ctx_str, add_special_tokens=False)],
                    dtype=jnp.int32,
                )
                z0 = jnp.zeros((1, critic.cfg.latent_dim), dtype=jnp.float32)
                gen = proposer.bridge.generate(
                    z0, z0, ctx_ids, max_new_tokens=36, eos_token_id=proposer.tokenizer.eos_token_id
                )
                txt = proposer.tokenizer.decode(np.asarray(gen[0]), skip_special_tokens=True).strip()
                first_line = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
                picked = infer_action_kind(first_line, default_kind="auto") if first_line else ActionCandidate("bash", "")
            elif mode == "jepa_softprompt_k1":
                cands = proposer.propose(critic, task.prompt, k=1, default_kind="auto", max_new_tokens=36, seed=idx)
                picked = cands[0] if cands else ActionCandidate("bash", "")
            else:
                cands = proposer.propose(critic, task.prompt, k=3, default_kind="auto", max_new_tokens=36, seed=idx)
                if cands:
                    res = critic.score_candidates(task.prompt, cands, num_samples=8, seed=idx)
                    picked = ActionCandidate(res.candidates[0].kind, res.candidates[0].text)
                else:
                    picked = ActionCandidate("bash", "")

            if picked.kind == task.kind:
                routed_ok += 1
            rc, out, err = execute_sandboxed(picked, sandbox_dir, db_path)
            if rc == 0:
                exec_ok += 1
            if picked.kind == task.kind and task.verify(rc, out, err):
                pass_ok += 1

        n = len(tasks)
        dt = time.perf_counter() - t0
        results[mode] = {
            "routing": routed_ok / n,
            "exec_valid": exec_ok / n,
            "pass_rate": pass_ok / n,
            "seconds": dt,
        }
        print(
            f"[MVP B | {mode:18s}] routing={routed_ok}/{n} ({routed_ok/n*100:.1f}%) | "
            f"exec_ok={exec_ok}/{n} ({exec_ok/n*100:.1f}%) | "
            f"PASS={pass_ok}/{n} ({pass_ok/n*100:.1f}%) | {dt:.1f}s",
            flush=True,
        )
    return results


def evaluate_mvp_a(
    critic: JEPACritic,
    tasks: list[EvalTask],
    sandbox_dir: Path,
    db_path: Path,
    ollama_model: str = "qwen2.5-coder:3b",
) -> dict[str, dict[str, float]]:
    """Compare Raw Ollama (k=1) vs JEPA Flow Critic Reranked (k=5) + DuckDB surprise logging."""
    mem = AgentMemory(db_path)
    schema = mem.get_schema_summary()
    results = {}

    for mode in ("ollama_raw_k1", "jepa_rerank_k5"):
        routed_ok = 0
        exec_ok = 0
        pass_ok = 0
        surp_pass, surp_fail = [], []
        t0 = time.perf_counter()

        for idx, task in enumerate(tasks):
            k = 1 if mode == "ollama_raw_k1" else 5
            prompt = _build_proposer_prompt(
                goal=task.prompt,
                k=k,
                task_type="auto",
                schema_summary=schema,
            )
            try:
                cands = propose_ollama(prompt, model=ollama_model, default_kind="auto")
            except Exception as exc:
                print(f"  ! Ollama error on {task.name}: {exc}", flush=True)
                continue
            if not cands:
                continue

            if mode == "ollama_raw_k1":
                picked = cands[0]
                res = critic.score_candidates(task.prompt, [picked], num_samples=8, seed=idx)
            else:
                res = critic.score_candidates(task.prompt, cands, num_samples=8, seed=idx)
                picked = ActionCandidate(res.candidates[0].kind, res.candidates[0].text)

            if picked.kind == task.kind:
                routed_ok += 1
            rc, out, err = execute_sandboxed(picked, sandbox_dir, db_path)
            if rc == 0:
                exec_ok += 1
            passed = picked.kind == task.kind and task.verify(rc, out, err)
            if passed:
                pass_ok += 1

            # Log to DuckDB and measure JEPA surprise on real outcome
            if mode == "jepa_rerank_k5":
                obs_text = f"exit={rc}\nstdout:\n{out[:400]}\nstderr:\n{err[:200]}"
                z_next = critic.encode_goal(obs_text)
                z_act = res.candidates[0].z_action
                tid, surp_l2, cos_err = mem.log_transition(
                    episode_id=idx + 1,
                    step_idx=1,
                    domain=task.kind,
                    goal=task.prompt,
                    state_summary=task.prompt,
                    action_type=picked.kind,
                    action_payload=picked.text,
                    z_state=res.z_x,
                    z_action=z_act,
                    z_pred=res.z_pred,
                    z_next=z_next,
                    flow_spread=res.spread,
                    margin=res.margin,
                    confidence=res.confidence,
                    succeeded=passed,
                    exit_code=rc,
                    error_code="" if passed else ("exec_err" if rc != 0 else "verify_fail"),
                    stdout=out[:500],
                    stderr=err[:300],
                    latency_ms=0,
                )
                (surp_pass if passed else surp_fail).append(surp_l2)

        n = len(tasks)
        dt = time.perf_counter() - t0
        results[mode] = {
            "routing": routed_ok / n,
            "exec_valid": exec_ok / n,
            "pass_rate": pass_ok / n,
            "seconds": dt,
        }
        extra = ""
        if surp_pass or surp_fail:
            sp = f"{np.mean(surp_pass):.2f}" if surp_pass else "n/a"
            sf = f"{np.mean(surp_fail):.2f}" if surp_fail else "n/a"
            extra = f" | mean_surprise(pass/fail)={sp}/{sf}"
        print(
            f"[MVP A | {mode:18s}] routing={routed_ok}/{n} ({routed_ok/n*100:.1f}%) | "
            f"exec_ok={exec_ok}/{n} ({exec_ok/n*100:.1f}%) | "
            f"PASS={pass_ok}/{n} ({pass_ok/n*100:.1f}%) | {dt:.1f}s{extra}",
            flush=True,
        )

    mem.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop execution benchmark for MVP A and MVP B.")
    parser.add_argument("--jepa-checkpoint", type=Path, default=Path("checkpoints/best_jepa_mixed_flow.pkl"))
    parser.add_argument("--soft-prompt-checkpoint", type=Path, default=Path("checkpoints/best_soft_prompt_nl2bash_spider.pkl"))
    parser.add_argument("--ollama-model", type=str, default="qwen2.5-coder:3b")
    parser.add_argument("--skip-mvp-a", action="store_true")
    parser.add_argument("--skip-mvp-b", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks (for fast smoke test)")
    args = parser.parse_args()

    tasks = build_eval_suite()
    if args.limit is not None:
        # Take balanced bash + sql slice
        half = max(1, args.limit // 2)
        bash_t = [t for t in tasks if t.kind == "bash"][:half]
        sql_t = [t for t in tasks if t.kind == "sql"][: args.limit - len(bash_t)]
        tasks = bash_t + sql_t

    tmp_root = Path(tempfile.mkdtemp(prefix="goyff_eval_"))
    try:
        sandbox_dir = tmp_root / "fs"
        sandbox_dir.mkdir()
        _setup_sandbox_dir(sandbox_dir)
        db_path = tmp_root / "eval_memory.duckdb"
        _setup_sandbox_db(db_path)

        print(f"Loaded {len(tasks)} sandboxed tasks (dir={sandbox_dir})", flush=True)
        critic = JEPACritic(args.jepa_checkpoint)

        if not args.skip_mvp_b:
            proposer = SoftPromptProposer(args.soft_prompt_checkpoint)
            evaluate_mvp_b(critic, proposer, tasks, sandbox_dir, db_path)

        if not args.skip_mvp_a:
            evaluate_mvp_a(critic, tasks, sandbox_dir, db_path, ollama_model=args.ollama_model)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
