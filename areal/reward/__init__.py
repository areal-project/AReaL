# SPDX-License-Identifier: Apache-2.0

import concurrent.futures
import math
import signal
import threading

from math_verify.grader import verify as math_verify_verify
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse

from areal.utils import logging

logger = logging.getLogger("RewardUtils")


class MathVerifyWorker:
    """Thin wrapper over math_verify with configurable extraction/precision.

    Uses ``parse()`` + ``verify()`` directly instead of ``math_metric()``
    so that signal-based timeouts can be disabled (``parsing_timeout=None``,
    ``timeout_seconds=None``). This avoids ``signal.alarm()`` which only
    works in the main thread. A thread-safe timeout is enforced via
    ``concurrent.futures`` instead. The thread-based timeout does not
    interrupt a running verification. Use ``verify_with_deadline``
    when running in a dedicated POSIX reward process's main thread.

    Args:
        try_extract_without_anchor: When False, only answers with explicit anchors
            (e.g., "answer = 1", "final answer = 1") are matched. When True,
            any numeric string in the text may be extracted.
        precision: Number of significant digits that must match.
        timeout: Thread-safe timeout in seconds for the entire verify call
            (parsing + comparison). ``None`` disables the timeout.

    Notes:
        Tune these knobs based on dataset format and model output style.
    """

    def __init__(
        self,
        try_extract_without_anchor=True,
        precision: int = 6,
        timeout: float | None = 5.0,
    ):
        self.gold_extraction_target = (
            ExprExtractionConfig(try_extract_without_anchor=try_extract_without_anchor),
            LatexExtractionConfig(),
        )
        self.pred_extraction_target = (
            ExprExtractionConfig(try_extract_without_anchor=try_extract_without_anchor),
            LatexExtractionConfig(),
        )
        self.precision = precision
        self.timeout = timeout

    def _verify_impl(self, response: str, ground_truth: str) -> float:
        """Core verification logic without timeout wrapper."""
        gold_parsed = parse(
            ground_truth,
            extraction_config=self.gold_extraction_target,
            parsing_timeout=None,
        )
        pred_parsed = parse(
            response,
            extraction_config=self.pred_extraction_target,
            parsing_timeout=None,
        )
        if not gold_parsed or not pred_parsed:
            return 0.0
        result = math_verify_verify(
            gold_parsed,
            pred_parsed,
            float_rounding=self.precision,
            timeout_seconds=None,
        )
        return 1.0 if result else 0.0

    def verify_with_deadline(
        self,
        response: str,
        ground_truth: str,
        *,
        timeout_seconds: float | None = None,
    ) -> float:
        """Verify with a process-local deadline using POSIX signal timers.

        This method must run in the main thread of a reward worker process.
        A verification deadline returns zero, while other exceptions
        propagate to the caller.

        The timer and previous signal handler are restored after each call.
        Signal handling cannot guarantee interruption of arbitrary native
        code.
        """
        timeout = (
            self.timeout if timeout_seconds is None else timeout_seconds
        )

        if timeout is None or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("A positive verifier deadline is required")

        if not all(
            hasattr(signal, name)
            for name in ("SIGALRM", "ITIMER_REAL", "setitimer", "getitimer")
        ):
            raise RuntimeError(
                "Process-local verifier deadlines require POSIX timers"
            )

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                "Verifier deadline requires the process main thread"
            )

        if any(signal.getitimer(signal.ITIMER_REAL)):
            raise RuntimeError("Unexpected active reward timer")

        class _VerifierDeadlineExpired(BaseException):
            pass

        def deadline_handler(_signum, _frame):
            raise _VerifierDeadlineExpired()

        previous_handler = signal.signal(
            signal.SIGALRM, deadline_handler
        )

        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            return self._verify_impl(response, ground_truth)

        except _VerifierDeadlineExpired:
            logger.warning(
                f"REWARD-VERIFY-DEADLINE: {timeout}s verifier deadline reached"
            )
            return 0.0

        except Exception:
            logger.exception("REWARD-VERIFY-ERROR")
            raise

        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)

    def verify(self, response: str, ground_truth: str) -> float:
        try:
            if self.timeout is None:
                return self._verify_impl(response, ground_truth)
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self._verify_impl, response, ground_truth)
                return future.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError:
            logger.warning(
                f"Timeout ({self.timeout}s) in MathVerifyWorker.verify for "
                f"response={response!r} and ground_truth={ground_truth!r}",
            )
            return 0.0
        except Exception:
            logger.warning(
                f"Exception in MathVerifyWorker.verify for response={response} and ground_truth={ground_truth}",
                exc_info=True,
            )
            return 0.0


_MATH_VERIFY_WORKER: MathVerifyWorker | None = None


def get_math_verify_worker() -> MathVerifyWorker:
    global _MATH_VERIFY_WORKER
    if _MATH_VERIFY_WORKER is None:
        _MATH_VERIFY_WORKER = MathVerifyWorker()
    return _MATH_VERIFY_WORKER


__all__ = [
    "MathVerifyWorker",
    "get_math_verify_worker",
    "gsm8k_reward_fn",
    "geometry3k_reward_fn",
    "clevr_count_70k_reward_fn",
]


_LAZY_IMPORTS = {
    "gsm8k_reward_fn": "areal.reward.gsm8k",
    "geometry3k_reward_fn": "areal.reward.geometry3k",
    "clevr_count_70k_reward_fn": "areal.reward.clevr_count_70k",
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        import importlib

        module = importlib.import_module(_LAZY_IMPORTS[name])
        val = getattr(module, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(__all__)
