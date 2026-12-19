# SPDX-License-Identifier: Apache-2.0

from areal.utils.timeutil import EpochStepTimeFreqCtl, FrequencyControl


def _count_triggers(ctl: FrequencyControl, n_checks: int) -> list[int]:
    return [i for i in range(1, n_checks + 1) if ctl.check()]


def test_load_state_dict_keeps_configured_step_frequency():
    old = FrequencyControl(frequency_steps=10)
    assert _count_triggers(old, 3) == []

    resumed = FrequencyControl(frequency_steps=2)
    resumed.load_state_dict(old.state_dict())

    assert resumed.frequency_steps == 2
    # Progress is restored: 3 steps already ran since the last trigger.
    assert resumed.total_steps == 3
    assert _count_triggers(resumed, 4) == [1, 3]


def test_load_state_dict_keeps_disabled_frequency():
    old = FrequencyControl(frequency_steps=1)
    resumed = FrequencyControl(frequency_steps=None)
    resumed.load_state_dict(old.state_dict())

    assert resumed.frequency_steps is None
    assert _count_triggers(resumed, 3) == []


def test_epoch_step_time_ctl_resume_uses_new_config():
    old = EpochStepTimeFreqCtl(freq_epoch=None, freq_step=100, freq_sec=None)
    for _ in range(5):
        assert not old.check(epochs=0, steps=1)

    resumed = EpochStepTimeFreqCtl(freq_epoch=None, freq_step=2, freq_sec=None)
    resumed.load_state_dict(old.state_dict())

    assert [resumed.check(epochs=0, steps=1) for _ in range(4)] == [
        True,
        False,
        True,
        False,
    ]
