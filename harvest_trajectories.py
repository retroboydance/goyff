"""Local sandboxed multi-step trajectory harvester for Language JEPA.

Runs multi-step Bash + DuckDB SQL episodes inside isolated temporary sandboxes,
logging full (episode_id, step_idx, z_state, z_action, z_pred, z_next, succeeded)
chains into a persistent DuckDB database (`trajectories.duckdb`) for:
  1. Outcome-transition continual replay (`replay_train.py --mode outcome`)
  2. Future multi-step Trajectory Flow / DDIM planning (H=6)
"""

import argparse
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import duckdb
import numpy as np

from eval_harness import _setup_sandbox_db, _setup_sandbox_dir, execute_sandboxed
from harness import (
    ActionCandidate,
    JEPACritic,
    SoftPromptProposer,
    _build_proposer_prompt,
    propose_ollama,
)
from memory import AgentMemory


@dataclass
class MultiStepTask:
    name: str
    goal: str
    verify: Callable[[Path, Path, list[dict]], bool]


def _notes_contain(db_path: Path, *substrings: str) -> bool:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con.execute("SELECT topic, content FROM notes").fetchall()
        blob = " ".join(f"{r[0]} {r[1]}" for r in rows).lower()
        return all(s.lower() in blob for s in substrings)
    except Exception:
        return False
    finally:
        con.close()


def _any_stdout_contains(history: list[dict], *substrings: str) -> bool:
    blob = "\n".join(s.get("stdout", "") for s in history if s.get("exit_code") == 0)
    return all(sub in blob for sub in substrings)


def _table_exists_with_rows(db_path: Path, table_name: str) -> bool:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cnt = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        return cnt > 0
    except Exception:
        return False
    finally:
        con.close()


def build_multistep_tasks() -> list[MultiStepTask]:
    """12 multi-step Bash + DuckDB SQL tasks requiring 2-4 coordinated tool calls."""
    return [
        MultiStepTask(
            name="err_count_to_notes",
            goal="Count how many lines in app.log contain ERROR, then insert a row into the DuckDB `notes` table with topic 'errors' and the count in content.",
            verify=lambda d, db, h: _notes_contain(db, "2"),
        ),
        MultiStepTask(
            name="csv_inspect_to_notes",
            goal="Find the csv file inside the workspace, count its lines, and save the filename and line count into the DuckDB `notes` table.",
            verify=lambda d, db, h: _notes_contain(db, "data.csv") or _notes_contain(db, "4"),
        ),
        MultiStepTask(
            name="oldest_singer_to_notes",
            goal="Query the `singer` table to find the name and age of the oldest singer, then save that singer's name and age into the `notes` table.",
            verify=lambda d, db, h: _notes_contain(db, "dan", "52"),
        ),
        MultiStepTask(
            name="disk_and_mem_check",
            goal="First check disk space with df -h, then check memory with free -h, then insert a short status summary into `notes`.",
            verify=lambda d, db, h: _any_stdout_contains(h, "Filesystem") and _table_exists_with_rows(db, "notes"),
        ),
        MultiStepTask(
            name="todo_to_notes",
            goal="Search code.py for any TODO comment, then insert that TODO text into the DuckDB `notes` table with topic 'todo'.",
            verify=lambda d, db, h: _notes_contain(db, "add tests"),
        ),
        MultiStepTask(
            name="unique_lines_to_notes",
            goal="Count the number of unique lines in notes.txt, then save that unique count into the DuckDB `notes` table.",
            verify=lambda d, db, h: _notes_contain(db, "4"),
        ),
        MultiStepTask(
            name="usa_avg_age_to_notes",
            goal="Compute the average age of singers from USA in the `singer` table, then insert the result into `notes`.",
            verify=lambda d, db, h: _notes_contain(db, "27.5") or _notes_contain(db, "27"),
        ),
        MultiStepTask(
            name="concerts_and_subfiles",
            goal="Query how many concerts happened in 2025 from the `concert` table, and also list all files inside the `sub` directory.",
            verify=lambda d, db, h: _any_stdout_contains(h, "2") and _any_stdout_contains(h, "data.csv"),
        ),
        MultiStepTask(
            name="create_log_stats_table",
            goal="Count INFO and ERROR lines in app.log, then create a DuckDB table `log_stats(level VARCHAR, cnt INTEGER)` and insert the ERROR count.",
            verify=lambda d, db, h: _table_exists_with_rows(db, "log_stats"),
        ),
        MultiStepTask(
            name="code_and_readme_lines",
            goal="Find all .py and .md files in the workspace and check their line counts using wc -l.",
            verify=lambda d, db, h: _any_stdout_contains(h, "code.py") and _any_stdout_contains(h, "readme.md"),
        ),
        MultiStepTask(
            name="join_singers_2025_to_notes",
            goal="Join `singer` and `concert` to find the names of singers who performed in 2025, then save those names into `notes`.",
            verify=lambda d, db, h: _notes_contain(db, "alice") and _notes_contain(db, "bob"),
        ),
        MultiStepTask(
            name="head_notes_and_tail_log",
            goal="Show the first 2 lines of notes.txt, then show the last 2 lines of app.log, then record a brief note in `notes`.",
            verify=lambda d, db, h: _any_stdout_contains(h, "alpha") and _any_stdout_contains(h, "ERROR timeout") and _table_exists_with_rows(db, "notes"),
        ),
    ]


def _format_state_summary(goal: str, history: list[dict]) -> str:
    if not history:
        return f"Goal: {goal}\nState: initial"
    lines = [f"Goal: {goal}"]
    for s in history[-3:]:
        out_snip = (s["stdout"] or s["stderr"] or "(empty)").strip().replace("\n", " | ")[:180]
        lines.append(f"Step {s['step']} [{s['kind'].upper()}] {s['cmd']} -> exit={s['exit_code']} | {out_snip}")
    return "\n".join(lines)


def harvest_episode(
    episode_id: int,
    task: MultiStepTask,
    critic: JEPACritic,
    store: AgentMemory,
    *,
    backend: str = "ollama",
    ollama_model: str = "qwen2.5-coder:3b",
    sp_proposer: SoftPromptProposer | None = None,
    max_steps: int = 4,
    k: int = 3,
    seed: int = 0,
) -> tuple[bool, list[dict]]:
    """Run one isolated multi-step episode and log every transition into `store`."""
    tmp_root = Path(tempfile.mkdtemp(prefix=f"goyff_ep{episode_id}_"))
    sandbox_dir = tmp_root / "fs"
    sandbox_dir.mkdir()
    _setup_sandbox_dir(sandbox_dir)
    ep_db_path = tmp_root / "ep.duckdb"
    _setup_sandbox_db(ep_db_path)

    # Seed the `notes` table inside the episode's sandbox DB (matching AgentMemory schema)
    con = duckdb.connect(str(ep_db_path))
    con.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER,
            topic VARCHAR,
            content VARCHAR
        );
    """)
    con.close()

    ep_mem = AgentMemory(ep_db_path)
    schema_summary = ep_mem.get_schema_summary()
    ep_mem.close()

    history: list[dict] = []
    step_records: list[dict] = []

    try:
        for step_idx in range(1, max_steps + 1):
            state_text = _format_state_summary(task.goal, history)
            z_state = critic.encode_goal(state_text)

            if backend == "ollama":
                prompt = _build_proposer_prompt(
                    goal=task.goal,
                    task_type="auto",
                    k=k,
                    schema_summary=schema_summary,
                    step_history=history,
                )
                try:
                    cands = propose_ollama(prompt, model=ollama_model, default_kind="auto")
                except Exception as exc:
                    print(f"  ! Ep {episode_id} step {step_idx} Ollama error: {exc}", flush=True)
                    break
            elif backend == "softprompt" and sp_proposer is not None:
                cands = sp_proposer.propose(
                    critic, state_text, k=k, default_kind="auto", max_new_tokens=40, seed=seed + step_idx
                )
            else:
                raise ValueError(f"Unsupported backend: {backend!r}")

            if not cands:
                break

            # Stop cleanly if proposer signals DONE
            if cands[0].kind == "done":
                break
            non_done = [c for c in cands if c.kind != "done"]
            if not non_done:
                break

            # For Ollama, keep candidate #1 directly (high accuracy) while scoring with JEPA for latents
            if backend == "ollama":
                picked = non_done[0]
                res = critic.score_candidates(state_text, [picked], num_samples=8, seed=seed + step_idx)
            else:
                res = critic.score_candidates(state_text, non_done, num_samples=8, seed=seed + step_idx)
                picked = ActionCandidate(res.candidates[0].kind, res.candidates[0].text)

            t0 = time.perf_counter()
            rc, out, err = execute_sandboxed(picked, sandbox_dir, ep_db_path)
            latency_ms = int((time.perf_counter() - t0) * 1000)

            step_entry = {
                "step": step_idx,
                "kind": picked.kind,
                "cmd": picked.text,
                "exit_code": rc,
                "stdout": out,
                "stderr": err,
            }
            history.append(step_entry)

            next_state_text = _format_state_summary(task.goal, history)
            z_next = critic.encode_goal(next_state_text)
            z_action = res.candidates[0].z_action
            step_ok = rc == 0

            tid, surp_l2, cos_err = store.log_transition(
                episode_id=episode_id,
                step_idx=step_idx,
                domain=picked.kind,
                goal=task.goal,
                state_summary=state_text,
                action_type=picked.kind,
                action_payload=picked.text,
                z_state=z_state,
                z_action=z_action,
                z_pred=res.z_pred,
                z_next=z_next,
                flow_spread=res.spread,
                margin=res.margin,
                confidence=res.confidence,
                succeeded=step_ok,
                exit_code=rc,
                error_code="" if step_ok else "exec_err",
                stdout=out[:600],
                stderr=err[:300],
                latency_ms=latency_ms,
            )
            step_records.append(
                {
                    "tid": tid,
                    "step": step_idx,
                    "kind": picked.kind,
                    "cmd": picked.text,
                    "exit_code": rc,
                    "surp_l2": surp_l2,
                }
            )

            # Check early goal completion after each step
            if task.verify(sandbox_dir, ep_db_path, history):
                break

        ep_succeeded = task.verify(sandbox_dir, ep_db_path, history)
        return ep_succeeded, step_records
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest multi-step sandboxed Bash+SQL trajectories into DuckDB.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_jepa_mixed_flow.pkl"))
    parser.add_argument("--soft-prompt-checkpoint", type=Path, default=Path("checkpoints/best_soft_prompt_nl2bash_spider.pkl"))
    parser.add_argument("--backend", choices=["ollama", "softprompt"], default="ollama")
    parser.add_argument("--model", type=str, default="qwen2.5-coder:3b")
    parser.add_argument("--db", type=Path, default=Path("trajectories.duckdb"))
    parser.add_argument("--replay-out", type=Path, default=Path("trajectories_replay.parquet"))
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fresh", action="store_true", help="Remove existing trajectory DB before harvesting")
    args = parser.parse_args()

    if args.fresh and args.db.exists():
        args.db.unlink()

    tasks = build_multistep_tasks()
    if args.limit is not None:
        tasks = tasks[: args.limit]

    critic = JEPACritic(args.checkpoint)
    sp_proposer = SoftPromptProposer(args.soft_prompt_checkpoint) if args.backend == "softprompt" else None
    store = AgentMemory(args.db)

    try:
        n_pass = 0
        total_steps = 0
        t0 = time.perf_counter()
        for ep_idx, task in enumerate(tasks, start=1):
            ep_id = store.next_episode_id()
            ok, steps = harvest_episode(
                ep_id,
                task,
                critic,
                store,
                backend=args.backend,
                ollama_model=args.model,
                sp_proposer=sp_proposer,
                max_steps=args.max_steps,
                seed=ep_idx * 17,
            )
            n_pass += int(ok)
            total_steps += len(steps)
            chain_str = " -> ".join(f"{s['kind'].upper()}(rc={s['exit_code']})" for s in steps) or "(empty)"
            print(
                f"[Ep {ep_id:2d} | {'PASS' if ok else 'FAIL'} | {len(steps)} steps] "
                f"{task.name:28s} | {chain_str}",
                flush=True,
            )

        dt = time.perf_counter() - t0
        n_exp = store.export_high_surprise_replay(args.replay_out, top_fraction=1.0)
        print(
            f"\nHarvest complete: {n_pass}/{len(tasks)} episodes passed ({n_pass/len(tasks)*100:.1f}%) | "
            f"{total_steps} transitions logged -> {args.db} | "
            f"exported {n_exp} rows -> {args.replay_out} ({dt:.1f}s)",
            flush=True,
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
