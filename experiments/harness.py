"""Install and invoke the existing GRC-Bench Colab environment, unchanged."""
import ast
from pathlib import Path
import shlex
import shutil

from training.common import ROOT, read_json, sha256, write_json


def helpers(config):
    support = ROOT / "support/grcbench_colab_steps.py"
    if not support.exists():
        support = Path(config["bench"]) / "handoff/colab/grcbench_colab_steps.py"
    source = support.read_text(encoding="utf-8").split("\nE_NAME = ", 1)[0]
    tree = ast.parse(source)
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                         and isinstance(node.value.func, ast.Name) and node.value.func.id == "step")
                 and not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "GPU"
                                                              for t in node.targets))]
    state = dict(DRIVE_FOLDER="grc-finetune", PACKAGE="grc-bench-colab.zip", GR_SETUP="ubuntu-26.04",
                 TIERS="F,A", LIMIT_K=0, LIMIT_F=10, LIMIT_A=6, JUDGE_IN_COLAB=False,
                 MODEL_STEPS=False, SERVER_URL="http://127.0.0.1:8181/v1",
                 RESULTS_DIR=str(Path(config["output"]) / "harness-setup"))
    exec(compile(tree, "grcbench_colab_setup", "exec"), state)
    state["INNER_ENV"]["TIKTOKEN_CACHE_DIR"] = str(state["CACHE"] / "tiktoken")
    return state


def ready(config, rootfs=Path("/opt/u2604")):
    path = Path(config["output"]) / "harness.json"
    if not path.exists():
        return False
    record = read_json(path)
    agent = Path(rootfs) / "root/grc-agent"
    installed = Path(rootfs) / "root/grc-bench-colab/SNAPSHOT.json"
    expected = Path(config["bench"]) / "SNAPSHOT.json"
    head = agent / ".git/HEAD"
    return ((agent / ".venv/bin/python").is_file()
            and installed.is_file() and expected.is_file() and head.is_file()
            and head.read_text().strip().startswith("6c98128")
            and record["snapshot"] == sha256(expected) == sha256(installed))


def setup(config):
    package = ROOT / "support/grc-bench-colab.zip"
    if not package.is_file():
        raise FileNotFoundError("Use the campaign Colab bundle, which contains the verified harness package")
    shutil.copy2(package, "/content/grc-bench-colab.zip")
    state = helpers(config)
    steps = [("1_machine", "machine"), ("2_package", "package"), ("3_namespaces", "namespaces"),
             ("4_gnuradio", "gnuradio"), ("5_grc_agent", "grc_agent"), ("6_llama_cpp", "llama"),
             ("7_pins", "pins"), ("7b_episode_sandbox", "episode_sandbox")]
    for key, function in steps:
        state["step"](key, function, state[function])
        if state["RESULT"]["steps"][key]["status"] != "ok":
            raise RuntimeError(f"Harness setup failed at {key}; inspect saved logs")
        if key == "1_machine":
            state["GPU"] = state["RESULT"]["steps"][key]
    write_json(Path(config["output"]) / "harness.json",
               dict(snapshot=sha256(Path(config["bench"]) / "SNAPSHOT.json"),
                    environment=state["INNER_ENV"], setup_output=str(state["DRIVE_OUT"])))
    return state


def invoke(config, arguments, name):
    state = helpers(config)
    record = read_json(Path(config["output"]) / "harness.json")
    state["INNER_ENV"].update(record["environment"])
    state["DRIVE_OUT"] = Path(config["output"]) / "evaluation-logs" / state["STAMP"]
    state["GPU"] = {}
    command = shlex.join([str(state["AGENT"] / ".venv/bin/python"), "-u", "-m", "experiments.evaluation", *arguments])
    code, _, _ = state["run_in"](command, "campaign_evaluation", name=name,
                                  show=1000, env={"PYTHONPATH": str(ROOT) + ":" + str(state["PKG"] / "src")})
    state["save"]()
    if code:
        raise RuntimeError(f"Harness command failed: {name}; completed task artifacts are retained")
