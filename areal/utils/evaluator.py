# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

from areal.api import FinetuneSpec
from areal.api.cli_args import EvaluatorConfig
from areal.utils import timeutil


class Evaluator:
    def __init__(self, config: EvaluatorConfig, ft_spec: FinetuneSpec):
        self.config = config
        self.ft_sepc = ft_spec
        self._eval_before_train_pending = config.eval_before_train
        self.freq_ctl = timeutil.EpochStepTimeFreqCtl(
            freq_epoch=config.freq_epochs,
            freq_step=config.freq_steps,
            freq_sec=config.freq_secs,
        )
        # Trainers dump the recover checkpoint before evaluating in the same
        # step. The first call of a step makes the frequency decision and later
        # calls of that step reuse it, so the checkpointed state already
        # accounts for this step and a resumed run keeps the same cadence.
        self._last_freq_check: tuple[int, bool] | None = None

    def state_dict(self):
        return self.freq_ctl.state_dict()

    def load_state_dict(self, state_dict):
        # Checkpoints written by the original eval_before_train implementation may
        # still carry a deferred initial trigger. Loading a checkpoint is a resume,
        # so that trigger must not be interpreted as a version-zero evaluation.
        state_dict = {
            **state_dict,
            "epoch": {**state_dict["epoch"], "initial_value": False},
        }
        self.freq_ctl.load_state_dict(state_dict)
        self._eval_before_train_pending = False
        self._last_freq_check = None

    def evaluate_before_train(self, evaluate_fn: Callable[[], None] | None) -> bool:
        """Run the configured initial evaluation without advancing its cadence.

        Passing ``None`` consumes the one-shot opportunity when evaluation inputs
        are unavailable, preventing a later trained model from being mislabeled as
        the initial baseline. A callback failure leaves the opportunity pending.
        """
        if not self._eval_before_train_pending:
            return False
        if evaluate_fn is None:
            self._eval_before_train_pending = False
            return False
        evaluate_fn()
        self._eval_before_train_pending = False
        return True

    def should_evaluate(self, step: int, global_step: int) -> bool:
        """Return whether ``global_step`` is an evaluation step.

        The frequency counters advance only on the first call for a step.
        """
        if self._last_freq_check is not None:
            last_global_step, should_evaluate = self._last_freq_check
            if last_global_step == global_step:
                return should_evaluate
        should_evaluate = self.freq_ctl.check(
            epochs=int(step == self.ft_sepc.steps_per_epoch - 1), steps=1
        )
        self._last_freq_check = (global_step, should_evaluate)
        return should_evaluate

    def evaluate(
        self,
        evaluate_fn: Callable,
        epoch: int,
        step: int,
        global_step: int,
    ):
        if not self.should_evaluate(step, global_step):
            return
        evaluate_fn()
