from pathlib import Path
import duckdb
import numpy as np


_SCHEMA_SQL = """
CREATE SEQUENCE IF NOT EXISTS transition_id_seq START 1;
CREATE SEQUENCE IF NOT EXISTS episode_id_seq START 1;
CREATE SEQUENCE IF NOT EXISTS note_id_seq START 1;

CREATE TABLE IF NOT EXISTS transitions (
    transition_id   BIGINT PRIMARY KEY DEFAULT nextval('transition_id_seq'),
    episode_id      BIGINT NOT NULL,
    step_idx        INTEGER NOT NULL,
    ts              TIMESTAMP DEFAULT current_timestamp,
    domain          VARCHAR NOT NULL,
    goal            VARCHAR NOT NULL,
    state_summary   VARCHAR,
    action_type     VARCHAR NOT NULL,
    action_payload  VARCHAR NOT NULL,
    z_state         FLOAT[256] NOT NULL,
    z_action        FLOAT[256] NOT NULL,
    z_pred          FLOAT[256] NOT NULL,
    z_next          FLOAT[256] NOT NULL,
    flow_spread     DOUBLE NOT NULL,
    margin          DOUBLE NOT NULL,
    confidence      VARCHAR NOT NULL,
    surprise_l2     DOUBLE NOT NULL,
    cosine_error    DOUBLE NOT NULL,
    succeeded       BOOLEAN NOT NULL,
    exit_code       INTEGER,
    error_code      VARCHAR,
    stdout          VARCHAR,
    stderr          VARCHAR,
    latency_ms      INTEGER
);

CREATE TABLE IF NOT EXISTS notes (
    id          BIGINT PRIMARY KEY DEFAULT nextval('note_id_seq'),
    created_at  TIMESTAMP DEFAULT current_timestamp,
    topic       VARCHAR NOT NULL,
    content     VARCHAR NOT NULL
);
"""


def is_read_only_sql(sql: str) -> bool:
    """Return True if SQL is a single read-only query (SELECT / WITH / EXPLAIN / PRAGMA / DESCRIBE)."""
    stripped = sql.strip().rstrip(";").strip()
    if not stripped or ";" in stripped:
        return False
    first = stripped.split(None, 1)[0].upper()
    if first not in {"SELECT", "WITH", "EXPLAIN", "PRAGMA", "DESCRIBE", "SHOW"}:
        return False
    upper = f" {stripped.upper()} "
    for kw in (
        " INSERT ",
        " UPDATE ",
        " DELETE ",
        " DROP ",
        " ALTER ",
        " CREATE ",
        " REPLACE ",
        " COPY ",
    ):
        if kw in upper:
            return False
    return True


def format_table(columns: list[str], rows: list[tuple], max_col_width: int = 48) -> str:
    """Format SQL query results as a clean, aligned ASCII table."""
    if not columns:
        return "(no columns returned)"
    if not rows:
        return "(0 rows)"

    def trunc(val) -> str:
        s = "NULL" if val is None else str(val).replace("\n", " ")
        return s if len(s) <= max_col_width else s[: max_col_width - 3] + "..."

    str_rows = [[trunc(v) for v in row] for row in rows]
    widths = [
        max(len(col), *(len(r[i]) for r in str_rows))
        for i, col in enumerate(columns)
    ]
    header = " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns))
    sep = "-+-".join("-" * widths[i] for i in range(len(columns)))
    body = "\n".join(
        " | ".join(r[i].ljust(widths[i]) for i in range(len(columns)))
        for r in str_rows
    )
    return f"{header}\n{sep}\n{body}"


def _as_vec256(vec: np.ndarray | None) -> list[float]:
    if vec is None:
        return [0.0] * 256
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 256:
        raise ValueError(f"Expected 256-dim latent vector, got shape {arr.shape}")
    return arr.tolist()


class AgentMemory:
    """Neuro-symbolic DuckDB episodic + statistics engine with FLOAT[256] vector SQL."""

    def __init__(self, db_path: Path = Path("agent_memory.duckdb")):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self.conn.execute(_SCHEMA_SQL)

    def close(self) -> None:
        self.conn.close()

    def next_episode_id(self) -> int:
        row = self.conn.execute("SELECT nextval('episode_id_seq')").fetchone()
        assert row is not None
        return int(row[0])

    def get_schema_summary(self) -> str:
        """Return table columns and row counts for all user tables in DuckDB."""
        tables = self.conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' "
            "ORDER BY table_name"
        ).fetchall()
        parts = []
        for (name,) in tables:
            count = self.conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            cols = self.conn.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'main' AND table_name = ? "
                "ORDER BY ordinal_position",
                [name],
            ).fetchall()
            col_list = ", ".join(f"{c} {t}" for c, t in cols)
            parts.append(f"-- Table `{name}` ({count} rows): ({col_list})")
        return "\n".join(parts)

    def log_transition(
        self,
        *,
        episode_id: int,
        step_idx: int,
        domain: str,
        goal: str,
        state_summary: str,
        action_type: str,
        action_payload: str,
        z_state: np.ndarray,
        z_action: np.ndarray,
        z_pred: np.ndarray,
        z_next: np.ndarray,
        flow_spread: float,
        margin: float,
        confidence: str,
        succeeded: bool,
        exit_code: int | None = None,
        error_code: str | None = None,
        stdout: str = "",
        stderr: str = "",
        latency_ms: int = 0,
    ) -> tuple[int, float, float]:
        """Log a full latent transition and return (transition_id, surprise_l2, cosine_error)."""
        zp = np.asarray(z_pred, dtype=np.float32)
        zn = np.asarray(z_next, dtype=np.float32)
        surprise_l2 = float(np.linalg.norm(zn - zp))
        cos_sim = float(
            np.dot(zn, zp)
            / max(float(np.linalg.norm(zn) * np.linalg.norm(zp)), 1e-8)
        )
        cosine_error = float(1.0 - cos_sim)

        row = self.conn.execute(
            """
            INSERT INTO transitions (
                episode_id, step_idx, domain, goal, state_summary,
                action_type, action_payload,
                z_state, z_action, z_pred, z_next,
                flow_spread, margin, confidence,
                surprise_l2, cosine_error, succeeded,
                exit_code, error_code, stdout, stderr, latency_ms
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?,
                CAST(? AS FLOAT[256]), CAST(? AS FLOAT[256]),
                CAST(? AS FLOAT[256]), CAST(? AS FLOAT[256]),
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?
            )
            RETURNING transition_id
            """,
            [
                int(episode_id),
                int(step_idx),
                domain,
                goal,
                state_summary[:1000],
                action_type.upper(),
                action_payload,
                _as_vec256(z_state),
                _as_vec256(z_action),
                _as_vec256(z_pred),
                _as_vec256(z_next),
                float(flow_spread),
                float(margin),
                confidence,
                surprise_l2,
                cosine_error,
                bool(succeeded),
                exit_code,
                error_code,
                stdout[:4000],
                stderr[:4000],
                int(latency_ms),
            ],
        ).fetchone()
        assert row is not None
        return int(row[0]), surprise_l2, cosine_error

    def execute_sql(self, sql: str) -> tuple[list[str], list[tuple], int]:
        """Execute a SQL statement against DuckDB and return (cols, rows, rowcount)."""
        cur = self.conn.execute(sql)
        if cur.description is not None:
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            return cols, rows, len(rows)
        return [], [], 0

    def recall_similar(
        self,
        z_query: np.ndarray,
        top_k: int = 5,
        min_cos: float = -1.0,
    ) -> list[dict]:
        """SIMD-accelerated vector recall directly inside DuckDB SQL."""
        rows = self.conn.execute(
            """
            SELECT
                transition_id,
                ts,
                action_type,
                goal,
                action_payload,
                succeeded,
                exit_code,
                surprise_l2,
                array_cosine_similarity(z_state, CAST(? AS FLOAT[256])) AS cos_sim
            FROM transitions
            WHERE array_cosine_similarity(z_state, CAST(? AS FLOAT[256])) >= ?
            ORDER BY cos_sim DESC
            LIMIT ?
            """,
            [_as_vec256(z_query), _as_vec256(z_query), float(min_cos), int(top_k)],
        ).fetchall()
        return [
            {
                "id": r[0],
                "ts": str(r[1]),
                "action_type": r[2],
                "goal": r[3],
                "action_payload": r[4],
                "succeeded": bool(r[5]),
                "exit_code": r[6],
                "surprise_l2": float(r[7]),
                "cos": float(r[8]),
            }
            for r in rows
        ]

    def empirical_action_priors(
        self,
        z_state: np.ndarray,
        min_cos: float = 0.70,
    ) -> list[dict]:
        """Rank action_types in similar historical states by 95% Wilson score lower bound."""
        vec = _as_vec256(z_state)
        rows = self.conn.execute(
            """
            WITH neighborhood AS (
                SELECT action_type, succeeded, surprise_l2
                FROM transitions
                WHERE array_cosine_similarity(z_state, CAST(? AS FLOAT[256])) >= ?
            ),
            agg AS (
                SELECT
                    action_type,
                    COUNT(*)::DOUBLE AS n,
                    AVG(CASE WHEN succeeded THEN 1.0 ELSE 0.0 END) AS p,
                    AVG(surprise_l2) AS avg_surprise
                FROM neighborhood
                GROUP BY action_type
            )
            SELECT
                action_type,
                n::INTEGER AS n,
                p AS success_rate,
                (
                    p + (1.96 * 1.96) / (2.0 * n)
                    - 1.96 * SQRT((p * (1.0 - p) + (1.96 * 1.96) / (4.0 * n)) / n)
                ) / (1.0 + (1.96 * 1.96) / n) AS wilson_lb,
                avg_surprise
            FROM agg
            ORDER BY wilson_lb DESC
            """,
            [vec, float(min_cos)],
        ).fetchall()
        return [
            {
                "action_type": r[0],
                "n": int(r[1]),
                "success_rate": float(r[2]),
                "wilson_lb": float(r[3]),
                "avg_surprise": float(r[4]),
            }
            for r in rows
        ]

    def surprise_drift_zscore(
        self,
        action_type: str,
        surprise_l2: float,
        window: int = 50,
    ) -> tuple[float | None, float | None, float | None, int]:
        """Compute Z-score of surprise_l2 against rolling baseline for action_type."""
        row = self.conn.execute(
            """
            WITH recent AS (
                SELECT surprise_l2
                FROM transitions
                WHERE action_type = ?
                ORDER BY transition_id DESC
                LIMIT ?
            )
            SELECT COUNT(*), AVG(surprise_l2), stddev_samp(surprise_l2)
            FROM recent
            """,
            [action_type.upper(), int(window)],
        ).fetchone()
        assert row is not None
        n, mean_s, std_s = int(row[0]), row[1], row[2]
        if n < 5 or std_s is None or std_s < 1e-6:
            return None, (float(mean_s) if mean_s is not None else None), None, n
        z_score = (float(surprise_l2) - float(mean_s)) / float(std_s)
        return float(z_score), float(mean_s), float(std_s), n

    def get_summary_stats(self) -> tuple[list[str], list[tuple]]:
        """Summary statistics grouped by action_type."""
        cols, rows, _ = self.execute_sql(
            """
            SELECT
                action_type,
                COUNT(*) AS n,
                ROUND(100.0 * AVG(CASE WHEN succeeded THEN 1.0 ELSE 0.0 END), 1) AS ok_pct,
                ROUND(AVG(flow_spread), 3) AS avg_spread,
                ROUND(AVG(surprise_l2), 2) AS avg_surprise,
                ROUND(AVG(latency_ms), 0) AS avg_ms
            FROM transitions
            GROUP BY action_type
            ORDER BY n DESC
            """
        )
        return cols, rows

    def export_high_surprise_replay(
        self,
        out_path: Path = Path("replay_high_surprise.parquet"),
        top_fraction: float = 0.20,
    ) -> int:
        """Export top-fraction highest-surprise transitions per action_type to Parquet."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        count_row = self.conn.execute(
            """
            WITH ranked AS (
                SELECT
                    *,
                    percent_rank() OVER (
                        PARTITION BY action_type ORDER BY surprise_l2 DESC
                    ) AS pr
                FROM transitions
            )
            SELECT COUNT(*) FROM ranked WHERE pr <= ?
            """,
            [float(top_fraction)],
        ).fetchone()
        n_rows = int(count_row[0]) if count_row else 0
        if n_rows == 0:
            return 0
        self.conn.execute(
            f"""
            COPY (
                WITH ranked AS (
                    SELECT
                        transition_id, episode_id, step_idx, ts, domain, goal,
                        action_type, action_payload, surprise_l2, cosine_error,
                        flow_spread, succeeded, exit_code, stdout, stderr
                    FROM transitions
                ),
                scored AS (
                    SELECT *, percent_rank() OVER (
                        PARTITION BY action_type ORDER BY surprise_l2 DESC
                    ) AS pr
                    FROM ranked
                )
                SELECT * EXCLUDE (pr) FROM scored WHERE pr <= {float(top_fraction)}
            ) TO '{str(out_path)}' (FORMAT PARQUET)
            """
        )
        return n_rows
