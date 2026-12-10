"""One reviewed project configuration; execution paths do not identify training."""
import math
from pathlib import Path
import yaml

from .common import code_identity, identity, read, write
from .profiles import profile


def validate(config):
    expected = {"version", "name", "model", "inputs", "data", "training", "execution", "storage"}
    if not isinstance(config, dict) or set(config) != expected or type(config['version']) is not int or config["version"] != 1:
        raise ValueError("Unsupported config keys/version; start with qoherent-ft init")
    p = profile(config["model"])
    data, train, execution, storage = (config[k] for k in ["data", "training", "execution", "storage"])
    schemas = {
        "inputs": {"qna", "traces", "dataset"},
        "data": {"preset", "system_prompt", "seed", "validation_fraction", "context", "validation_per_kind", "exclude_ids", "reserved_ids", "canaries", "tool_output_cap"},
        "training": {"epochs", "max_steps", "gradient_accumulation", "learning_rate", "rank", "alpha", "dropout", "warmup_ratio", "max_grad_norm", "seed", "checkpoint_steps", "checkpoint_minutes", "trace_fraction"},
        "execution": {"max_hours", "hourly_usd", "interruptible", "allow_hardware_change"},
        "storage": {"remote", "scratch"},
    }
    for key, fields in schemas.items():
        if not isinstance(config[key], dict) or set(config[key]) != fields:
            raise ValueError(f"Invalid {key} keys; expected {sorted(fields)}")
    inputs = config["inputs"]
    if not isinstance(config['name'], str) or not config['name']:
        raise ValueError('name must be nonempty')
    if any(v is not None and (not isinstance(v, str) or not v) for v in inputs.values()):
        raise ValueError('Input paths must be nonempty strings or null')
    if bool(inputs["dataset"]) == bool(inputs["qna"] or inputs["traces"]):
        raise ValueError("Supply a dataset folder OR Q&A/traces")
    if data["preset"] not in {"generic", "qoherent"} or not isinstance(data["system_prompt"], str):
        raise ValueError("Invalid data preset/system prompt")
    positive = [(data, "context"), (data, "validation_per_kind"), (train, "gradient_accumulation"),
                (train, "rank"), (train, "alpha"), (train, "checkpoint_steps")]
    for group, key in positive:
        if type(group[key]) is not int or group[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if data["context"] > 32768:
        raise ValueError("V1 supports training contexts up to 32768; preflight still must pass")
    for seed in (data['seed'], train['seed']):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Seeds must be unsigned 32-bit integers')
    if data['tool_output_cap'] is not None and (type(data['tool_output_cap']) is not int or data['tool_output_cap'] != 4096):
        raise ValueError('Only the frozen 4096-token tool cap is supported')
    if storage['scratch'] is not None:
        raise ValueError('V1 caches use QOHERENT_FT_CACHE and HF_HOME; leave storage.scratch null')
    if (train["epochs"] is None) == (train["max_steps"] is None):
        raise ValueError("Set epochs OR max_steps, not both")
    for key in ["epochs", "max_steps"]:
        if train[key] is not None and (type(train[key]) is not int or train[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    limits = [(data["validation_fraction"], 0, .5, False), (train["learning_rate"], 0, .01, False),
              (train["dropout"], 0, 1, True), (train["warmup_ratio"], 0, 1, True),
              (train["max_grad_norm"], 0, 100, False), (train["checkpoint_minutes"], 0, 1440, False),
              (execution["max_hours"], 0, 168, False)]
    for value, low, high, inclusive in limits:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not (low <= value < high if inclusive else low < value <= high):
            raise ValueError("Invalid finite numeric configuration value")
    ratio = train["trace_fraction"]
    if ratio is not None and (type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 <= ratio <= 1):
        raise ValueError("trace_fraction must be null or between 0 and 1")
    rate = execution["hourly_usd"]
    if rate is not None and (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
        raise ValueError("hourly_usd must be null or positive")
    if not isinstance(execution["interruptible"], bool) or not isinstance(execution["allow_hardware_change"], bool):
        raise ValueError("Execution switches must be booleans")
    if execution["interruptible"] and not storage["remote"]:
        raise ValueError("Interruptible mode requires a configured remote checkpoint destination")
    remote = storage["remote"]
    if remote is not None and (not isinstance(remote, str) or ":" not in remote or remote.startswith(("-", "/")) or any(c in remote for c in ["\n", "\r"])):
        raise ValueError("remote must be an rclone remote:path, never a shell command or credential")
    for key in ["exclude_ids", "reserved_ids", "canaries"]:
        if not isinstance(data[key], list) or not all(isinstance(v, str) for v in data[key]):
            raise ValueError(f"{key} must be a list of strings")
    return p


def load(root):
    root = Path(root).resolve()
    with (root / "config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    validate(config)
    return config


def initialize(root, model, qna=None, traces=None, dataset=None, preset="generic", remote=None, interruptible=False):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose a new project directory; existing runs are never overwritten")
    p = profile(model)
    config = dict(version=1, name=root.name, model=model,
        inputs={k: str(Path(v).resolve()) if v else None for k, v in dict(qna=qna, traces=traces, dataset=dataset).items()},
        data=dict(preset=preset, system_prompt="You are a helpful assistant.", seed=42, validation_fraction=.1,
                  context=p["context"], validation_per_kind=64, exclude_ids=[], reserved_ids=[], canaries=[], tool_output_cap=None),
        training=dict(epochs=1, max_steps=None, gradient_accumulation=8, learning_rate=p["learning_rate"],
                      rank=16, alpha=32, dropout=.05, warmup_ratio=.03, max_grad_norm=1., seed=42,
                      checkpoint_steps=25, checkpoint_minutes=15, trace_fraction=None),
        execution=dict(max_hours=24., hourly_usd=None, interruptible=interruptible, allow_hardware_change=False),
        storage=dict(remote=remote, scratch=None))
    if preset == "qoherent":
        from .common import PACKAGE
        preset_data = read(PACKAGE / "assets/qoherent.json")
        config["data"].update({k: preset_data[k] for k in ["system_prompt", "exclude_ids", "canaries", "tool_output_cap"]})
    validate(config)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (root / ".gitignore").write_text("*\n!.gitignore\n", encoding="utf-8")
    return config


def preparation_key(config):
    return identity(dict(model=profile(config["model"]), inputs=config["inputs"], data=config["data"], code=code_identity()))


def experiment_key(config, prepared):
    return identity(dict(model=profile(config["model"]), prepared=prepared["identity"],
                         training=config["training"], code=code_identity()))
