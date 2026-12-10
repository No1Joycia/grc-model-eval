"""Human-readable progress and small, durable status files for long training runs."""
import time
from datetime import datetime, timezone
from pathlib import Path

from training.common import write_json


def duration(seconds):
    if seconds is None:
        return "measuring"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s"


class Progress:
    def __init__(self, output, clock=time.monotonic):
        output = Path(output)
        self.path = output.parent / "status" / f"{output.name}.json"
        self.clock = clock
        self.started = clock()
        self.training_started = None
        self.start_step = 0
        self.validation_count = 0
        self.validation_total = 0
        self.state = {"stage": output.name, "output": str(output), "phase": "starting"}

    def update(self, phase=None, message=None, announce=True, **values):
        if phase is not None:
            self.state["phase"] = phase
        self.state.update(values)
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.state["session_elapsed_seconds"] = round(self.clock() - self.started, 1)
        if message:
            self.state["message"] = message
        write_json(self.path, self.state)
        if announce:
            print(f"[{self.state['stage']}] {self.state['phase']}: {message or ''}", flush=True)

    def begin_training(self, state):
        self.training_started = self.clock()
        self.start_step = state.global_step
        self.step(state)

    def begin_validation(self, label, total):
        self.validation_label = label
        self.validation_count = 0
        self.validation_total = total
        self.update("validation", f"{label}: 0/{total} batches")

    def validation_step(self):
        self.validation_count += 1
        if self.validation_count % 10 == 0 or self.validation_count == self.validation_total:
            self.update("validation", f"{self.validation_label}: "
                        f"{self.validation_count}/{self.validation_total} batches")

    def step(self, state, **values):
        total = state.max_steps
        elapsed = self.clock() - self.training_started if self.training_started is not None else 0
        completed = state.global_step - self.start_step
        eta = elapsed / completed * max(0, total - state.global_step) if completed > 0 else None
        percent = 100 * state.global_step / total if total > 0 else 0
        self.update("training", f"step {state.global_step}/{total} ({percent:.1f}%), "
                    f"epoch {(state.epoch or 0):.3f}; estimated remaining {duration(eta)}",
                    step=state.global_step, total_steps=total, percent=round(percent, 2),
                    epoch=state.epoch, eta_seconds=round(eta) if eta is not None else None, **values)


class ProgressCallback:
    """Mixin kept independent of torch so status formatting can be tested cheaply."""
    def __init__(self, progress):
        self.progress = progress

    def on_train_begin(self, args, state, control, **kwargs):
        self.progress.begin_training(state)

    def on_step_end(self, args, state, control, **kwargs):
        self.progress.step(state)

    def on_log(self, args, state, control, logs=None, **kwargs):
        values = {key: value for key, value in (logs or {}).items()
                  if key in ("loss", "learning_rate", "eval_loss", "grad_norm")}
        if values:
            self.progress.update(announce=False, **values)

    def on_prediction_step(self, args, state, control, **kwargs):
        self.progress.validation_step()
