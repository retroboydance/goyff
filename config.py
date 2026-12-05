from dataclasses import dataclass, field


@dataclass
class EncoderConfig:
    preset: str = "modern_bert_base_en"
    tokenizer_name: str = "answerdotai/ModernBERT-base"
    lora_rank: int = 32
    in_dim: int = 768
    proj_hidden_dim: int = 1536
    pooling: str = "attention"  # "attention" or "mean"


@dataclass
class PredictorConfig:
    kind: str = "mlp"  # "mlp" (Phase 1) or "flow" (Phase 2 AdaLN-MLP CFM)
    hidden_dim: int = 512
    cond_dim: int = 0
    num_hidden_layers: int = 2
    use_residual: bool = False
    # Phase 2 AdaLN-MLP Conditional Flow Matching settings
    num_blocks: int = 3
    time_embed_dim: int = 128
    num_train_samples: int = 4
    num_sample_steps: int = 16


@dataclass
class SIGRegConfig:
    num_slices: int = 256
    num_knots: int = 17
    t_max: float = 5.0
    lambd: float = 0.05
    stop_grad_target: bool = False


@dataclass
class DataConfig:
    name: str = "spider"
    dataset_name: str = "xlangai/spider"
    dataset_subset: str | None = None
    data_files: str | None = None
    train_split: str = "train"
    val_split: str = "validation"
    x_field: str = "question"
    y_field: str = "query"
    cond_field: str | None = None
    cond_max_length: int | None = None
    flatten_field: str | None = None
    max_train_examples: int | None = None
    max_val_examples: int | None = None
    train_stream_skip: int = 0
    streaming: bool = False
    strip_x_from_y: bool = False
    batch_size: int = 32
    mix_slots: dict[str, int] | None = None
    steps_per_epoch: int | None = None


DATASET_PRESETS: dict[str, dict] = {
    "spider": {
        "max_length": 128,
        "data": DataConfig(
            name="spider",
            dataset_name="xlangai/spider",
            dataset_subset=None,
            train_split="train",
            val_split="validation",
            x_field="question",
            y_field="query",
            batch_size=32,
        ),
    },
    "gsm8k": {
        "max_length": 256,
        "data": DataConfig(
            name="gsm8k",
            dataset_name="openai/gsm8k",
            dataset_subset="main",
            train_split="train",
            val_split="test",
            x_field="question",
            y_field="answer",
            batch_size=32,
        ),
    },
    "leandojo": {
        "max_length": 256,
        "data": DataConfig(
            name="leandojo",
            dataset_name="tasksource/leandojo",
            dataset_subset=None,
            train_split="train",
            val_split="validation",
            x_field="state_before",
            y_field="state_after",
            cond_field="tactic",
            cond_max_length=64,
            flatten_field="traced_tactics",
            max_train_examples=20000,
            max_val_examples=2000,
            batch_size=16,
        ),
    },
    "codesearchnet": {
        "max_length": 256,
        "data": DataConfig(
            name="codesearchnet",
            dataset_name="claudios/code_search_net",
            dataset_subset="python",
            train_split="train",
            val_split="validation",
            x_field="func_documentation_string",
            y_field="func_code_string",
            max_train_examples=20000,
            max_val_examples=2000,
            streaming=True,
            strip_x_from_y=True,
            batch_size=32,
        ),
    },
    "nl2bash": {
        "max_length": 128,
        "data": DataConfig(
            name="nl2bash",
            dataset_name="westenfelder/NL2SH-ALFA",
            dataset_subset="train",
            train_split="train[2000:22000]",
            val_split="train[:2000]",
            x_field="nl",
            y_field="bash",
            batch_size=32,
        ),
    },
    "commitpack": {
        "max_length": 256,
        "data": DataConfig(
            name="commitpack",
            dataset_name="json",
            data_files="hf://datasets/bigcode/commitpackft/data/python/data.jsonl",
            train_split="train",
            val_split="train",
            x_field="old_contents",
            y_field="new_contents",
            cond_field="subject",
            cond_max_length=64,
            max_train_examples=20000,
            max_val_examples=2000,
            train_stream_skip=2000,
            streaming=True,
            batch_size=16,
        ),
    },
    "mixed": {
        "max_length": 256,
        "data": DataConfig(
            name="mixed",
            dataset_name="mixed",
            cond_field="tactic",
            cond_max_length=64,
            batch_size=20,
            mix_slots={
                "leandojo": 6,
                "gsm8k": 4,
                "nl2bash": 4,
                "codesearchnet": 3,
                "spider": 3,
            },
            steps_per_epoch=500,
        ),
    },
}


def apply_scale_preset(cfg: "JEPAConfig", scale: str) -> "JEPAConfig":
    """Apply hardware scale presets ('local' = 8 GB GPU, 'a100' = 40/80 GB GPU, 'v6e-4' = 4x TPU v6e)."""
    if scale == "local":
        return cfg
    if scale in ("a100", "v6e-4"):
        cfg.encoder.preset = "modern_bert_large_en"
        cfg.encoder.tokenizer_name = "answerdotai/ModernBERT-large"
        cfg.encoder.in_dim = 1024
        cfg.encoder.proj_hidden_dim = 2048
        cfg.max_length = 512
        cfg.predictor.num_train_samples = 8
        if cfg.data.cond_max_length is not None:
            cfg.data.cond_max_length = 128

        if scale == "a100":
            cfg.data.batch_size = 128
            if cfg.data.mix_slots is not None:
                cfg.data.mix_slots = {
                    "leandojo": 32,
                    "commitpack": 24,
                    "gsm8k": 24,
                    "nl2bash": 20,
                    "codesearchnet": 16,
                    "spider": 12,
                }
                cfg.data.steps_per_epoch = 1000
        else:  # v6e-4 (4 x 32 GB HBM TPU v6e, SPMD data-parallel)
            cfg.data.batch_size = 256  # 64 per chip x 4 chips
            cfg.train.learning_rate = 1.5e-4
            cfg.train.num_epochs = 15
            if cfg.data.mix_slots is not None:
                cfg.data.mix_slots = {
                    "leandojo": 64,
                    "commitpack": 48,
                    "gsm8k": 48,
                    "nl2bash": 40,
                    "codesearchnet": 32,
                    "spider": 24,
                }  # B=256, B_cond=112 — all slots divisible by 4
                cfg.data.steps_per_epoch = 500  # 128k pairs/epoch

        cfg.soft_prompt.llm_preset = "qwen2.5_coder_1.5b"
        cfg.soft_prompt.llm_tokenizer_name = "Qwen/Qwen2.5-Coder-1.5B"
        cfg.soft_prompt.max_seq_length = 512
        return cfg
    raise ValueError(f"Unknown scale preset {scale!r}; expected 'local', 'a100', or 'v6e-4'")


def scale_mix_slots(slots: dict[str, int], target_batch_size: int) -> dict[str, int]:
    """Scale integer per-domain slots proportionally to sum to target_batch_size."""
    total = sum(slots.values())
    if total == target_batch_size:
        return dict(slots)
    names = list(slots.keys())
    raw = [slots[k] * target_batch_size / total for k in names]
    scaled = [max(1, int(round(v))) for v in raw]
    # Adjust largest slot(s) so sum matches target_batch_size exactly
    while sum(scaled) > target_batch_size:
        idx = max(range(len(scaled)), key=lambda i: scaled[i])
        scaled[idx] -= 1
    while sum(scaled) < target_batch_size:
        idx = max(range(len(scaled)), key=lambda i: raw[i] - scaled[i])
        scaled[idx] += 1
    return dict(zip(names, scaled))


def apply_dataset_preset(cfg: "JEPAConfig", preset_name: str) -> "JEPAConfig":
    if preset_name not in DATASET_PRESETS:
        raise ValueError(
            f"Unknown dataset preset {preset_name!r}; choose from {sorted(DATASET_PRESETS)}"
        )
    preset = DATASET_PRESETS[preset_name]
    cfg.max_length = preset["max_length"]
    data_dict = dict(preset["data"].__dict__)
    if data_dict.get("mix_slots") is not None:
        data_dict["mix_slots"] = dict(data_dict["mix_slots"])
    cfg.data = DataConfig(**data_dict)
    cfg.predictor.cond_dim = (
        cfg.latent_dim if cfg.data.cond_field is not None else 0
    )
    return cfg


@dataclass
class TrainConfig:
    num_epochs: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    warmup_fraction: float = 0.05
    max_grad_norm: float = 1.0
    log_every: int = 10
    eval_every_epochs: int = 1
    checkpoint_dir: str = "checkpoints"
    save_best: bool = True


@dataclass
class SoftPromptConfig:
    llm_preset: str = "qwen2.5_coder_0.5b"  # or "qwen2.5_coder_1.5b" on A100
    llm_tokenizer_name: str = "Qwen/Qwen2.5-Coder-0.5B"
    num_prefix_tokens: int = 8
    hidden_dim: int = 1024
    max_seq_length: int = 256
    learning_rate: float = 3e-4


@dataclass
class JEPAConfig:
    latent_dim: int = 256
    max_length: int = 128
    seed: int = 0
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    sigreg: SIGRegConfig = field(default_factory=SIGRegConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    soft_prompt: SoftPromptConfig = field(default_factory=SoftPromptConfig)
