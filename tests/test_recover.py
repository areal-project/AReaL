"""Tests for the recovery configuration and functionality."""

import dataclasses
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, create_autospec

import pytest

from areal.api.cli_args import EvaluatorConfig, RecoverConfig
from areal.api.io_struct import FinetuneSpec, StepInfo, WeightUpdateMeta
from areal.utils import checkpoint_pointer
from areal.utils.evaluator import Evaluator
from areal.utils.recover import (
    RecoverHandler,
    RecoverInfo,
    check_if_auto_recover,
    check_if_recover,
)
from areal.utils.saver import Saver
from areal.v2.training_service.controller.controller import (
    GatewayTrainController,
)


class TestRecoverConfig:
    """Tests for RecoverConfig dataclass validation."""

    def test_default_values(self):
        """Test that default values are set correctly."""
        config = RecoverConfig(
            experiment_name="test_exp",
            trial_name="test_trial",
            fileroot="/tmp",
        )
        assert config.mode == "disabled"
        assert config.retries == 3

    def test_optimizer_state_is_saved_and_loaded_by_default(self):
        """Test that recovery round-trips optimizer state unless opted out.

        Megatron's optimizer save used to fail under megatron-core >=0.16 --
        the default fully_sharded_model_space sharding emits flattened_range,
        which ShardedTensor.validate_metadata_integrity() rejects. The
        stop-gap was to flip these flags on. The checkpointer now requests
        dp_reshardable sharding instead, so recovery keeps Adam moments and
        these must stay off by default: resuming with reset moments at full
        learning rate destabilizes training.
        """
        config = RecoverConfig(
            experiment_name="test_exp",
            trial_name="test_trial",
            fileroot="/tmp",
        )
        assert config.no_save_optim is False
        assert config.no_load_optim is False

    @pytest.mark.parametrize("field_name", ["no_save_optim", "no_load_optim"])
    def test_optim_flag_help_does_not_claim_megatron_requirement(self, field_name):
        """Test that the optim-skip flags are not documented as required.

        The old help text called no_save_optim "required" for Megatron with a
        distributed optimizer. That workaround is obsolete, and following it
        silently discards Adam moments across recovery.
        """
        help_text = next(
            f.metadata["help"]
            for f in dataclasses.fields(RecoverConfig)
            if f.name == field_name
        )
        assert "flattened_range" not in help_text
        assert "required" not in help_text.lower()

    @pytest.mark.parametrize("mode", ["on", "off", "auto", "disabled"])
    def test_valid_modes(self, mode):
        """Test that all valid modes are accepted."""
        config = RecoverConfig(
            experiment_name="test_exp",
            trial_name="test_trial",
            fileroot="/tmp",
            mode=mode,
        )
        assert config.mode == mode

    @pytest.mark.parametrize("mode", ["fault", "resume", "invalid", "ON", "OFF", ""])
    def test_invalid_modes(self, mode):
        """Test that invalid modes raise ValueError with helpful message."""
        with pytest.raises(ValueError) as exc_info:
            RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot="/tmp",
                mode=mode,
            )
        error_msg = str(exc_info.value)
        assert f"Invalid recover mode '{mode}'" in error_msg
        assert "fault" in error_msg and "resume" in error_msg  # Migration hint


class TestCheckIfRecover:
    """Tests for the check_if_recover function."""

    @pytest.mark.parametrize("mode", ["disabled", "off"])
    def test_disabled_modes_return_false(self, mode):
        """Test that disabled modes always return False."""
        config = RecoverConfig(
            experiment_name="test_exp",
            trial_name="test_trial",
            fileroot="/tmp",
            mode=mode,
        )
        # Should return False regardless of run_id
        assert check_if_recover(config, 0) is False
        assert check_if_recover(config, 1) is False
        assert check_if_recover(config, 10) is False

    @pytest.mark.parametrize("mode", ["on", "auto"])
    def test_enabled_modes_check_for_checkpoint(self, mode):
        """Test that enabled modes check for existing checkpoints."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode=mode,
            )
            # No checkpoint exists, should return False
            assert check_if_recover(config, 0) is False

    @pytest.mark.parametrize("run_id", [0, 1, 5, 100])
    def test_run_id_parameter_unused(self, run_id):
        """Test that run_id parameter doesn't affect the result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Test with disabled mode
            config_disabled = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="disabled",
            )
            assert check_if_recover(config_disabled, run_id) is False

            # Test with enabled mode (no checkpoint)
            config_enabled = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="on",
            )
            # Result should be the same regardless of run_id
            result = check_if_recover(config_enabled, run_id)
            assert result == check_if_recover(config_enabled, 0)


class TestCheckIfAutoRecover:
    """Tests for the check_if_auto_recover function."""

    def test_no_checkpoint_returns_false(self):
        """Test that missing checkpoint returns False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="on",
            )
            assert check_if_auto_recover(config) is False

    def test_empty_directory_returns_false(self):
        """Test that empty directory (no checkpoint) returns False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="on",
            )
            assert check_if_auto_recover(config) is False


class TestModeEquivalence:
    """Tests to verify mode equivalences (on=auto, off=disabled)."""

    def test_on_equals_auto(self):
        """Test that 'on' and 'auto' modes behave identically."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_on = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="on",
            )
            config_auto = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="auto",
            )
            # Both should return the same result
            assert check_if_recover(config_on, 0) == check_if_recover(config_auto, 0)

    def test_off_equals_disabled(self):
        """Test that 'off' and 'disabled' modes behave identically."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_off = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="off",
            )
            config_disabled = RecoverConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=tmpdir,
                mode="disabled",
            )
            # Both should return False
            assert check_if_recover(config_off, 0) is False
            assert check_if_recover(config_disabled, 0) is False


class TestRecoverHandler:
    @staticmethod
    def _make_handler(tmpdir: str, mode: str, **config_kwargs) -> RecoverHandler:
        config = RecoverConfig(
            experiment_name="test_exp",
            trial_name="test_trial",
            fileroot=tmpdir,
            mode=mode,
            **config_kwargs,
        )
        ft_spec = FinetuneSpec(
            total_train_epochs=1,
            dataset_size=8,
            train_batch_size=2,
        )
        return RecoverHandler(config, ft_spec)

    @staticmethod
    def _make_gateway_controller() -> GatewayTrainController:
        return GatewayTrainController.__new__(GatewayTrainController)

    @staticmethod
    def _dump_dependencies():
        saver = Mock()
        saver.state_dict.return_value = {}
        evaluator = Mock()
        evaluator.state_dict.return_value = {}
        stats_logger = Mock()
        stats_logger.state_dict.return_value = {}
        dataloader = Mock()
        dataloader.state_dict.return_value = {}
        dataloader.sampler = None
        return saver, evaluator, stats_logger, dataloader

    @staticmethod
    def _step_info(handler: RecoverHandler, global_step: int = 3) -> StepInfo:
        return StepInfo(
            epoch=0,
            epoch_step=global_step,
            global_step=global_step,
            steps_per_epoch=handler.ft_spec.steps_per_epoch,
        )

    def test_dump_sync_engine_publishes_generation(self, tmp_path):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        engine = Mock()
        engine.config = SimpleNamespace(
            backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
        )

        handler.dump(
            engine,
            self._step_info(handler),
            *self._dump_dependencies(),
            tokenizer=Mock(),
            processor=Mock(),
        )

        save_root = Saver.get_save_root("test_exp", "test_trial", str(tmp_path))
        assert checkpoint_pointer.read_latest(save_root).global_step == 3
        meta = engine.save.call_args.args[0]
        assert meta.tokenizer is None and meta.processor is None
        assert meta.path == checkpoint_pointer.payload_dir(
            checkpoint_pointer.generation_dir(save_root, 3), "default"
        )
        assert meta.checkpoint_pointer_path is None

    def test_dump_async_megatron_defers_pointer_to_finalize(self, tmp_path):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        engine = Mock()
        engine.config = SimpleNamespace(
            backend="megatron:d1", megatron=SimpleNamespace(async_save=True)
        )

        handler.dump(
            engine,
            self._step_info(handler),
            *self._dump_dependencies(),
        )

        save_root = Saver.get_save_root("test_exp", "test_trial", str(tmp_path))
        assert checkpoint_pointer.read_latest(save_root) is None
        meta = engine.save.call_args.args[0]
        assert meta.wait_for_async_save is False
        assert meta.checkpoint_pointer_path == checkpoint_pointer.latest_path(save_root)

        checkpoint_pointer.publish_latest(save_root, meta.checkpoint_pointer_value)
        assert checkpoint_pointer.read_latest(save_root).global_step == 3

    def test_dump_multiple_async_engines_waits_before_deferred_publication(
        self, tmp_path
    ):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        save_order = []
        actor = Mock()
        actor.save.side_effect = lambda _meta: save_order.append("default")
        actor.config = SimpleNamespace(
            backend="megatron:d1", megatron=SimpleNamespace(async_save=True)
        )
        critic = Mock()
        critic.save.side_effect = lambda _meta: save_order.append("critic")
        critic.config = SimpleNamespace(
            backend="megatron:d1", megatron=SimpleNamespace(async_save=True)
        )

        handler.dump(
            {"default": actor, "critic": critic},
            self._step_info(handler),
            *self._dump_dependencies(),
        )

        save_root = Saver.get_save_root("test_exp", "test_trial", str(tmp_path))
        assert checkpoint_pointer.read_latest(save_root) is None
        assert save_order == ["default", "critic"]

        actor_meta = actor.save.call_args.args[0]
        assert actor_meta.wait_for_async_save is True
        assert actor_meta.checkpoint_pointer_path is None

        critic_meta = critic.save.call_args.args[0]
        assert critic_meta.wait_for_async_save is False
        assert critic_meta.checkpoint_pointer_path == checkpoint_pointer.latest_path(
            save_root
        )

        checkpoint_pointer.publish_latest(
            save_root, critic_meta.checkpoint_pointer_value
        )
        assert checkpoint_pointer.read_latest(save_root).global_step == 3

    def test_dump_mixed_engines_saves_async_publisher_last(self, tmp_path):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        save_order = []
        actor = Mock()
        actor.save.side_effect = lambda _meta: save_order.append("default")
        actor.config = SimpleNamespace(
            backend="megatron:d1", megatron=SimpleNamespace(async_save=True)
        )
        critic = Mock()
        critic.save.side_effect = lambda _meta: save_order.append("critic")
        critic.config = SimpleNamespace(
            backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
        )

        handler.dump(
            {"default": actor, "critic": critic},
            self._step_info(handler),
            *self._dump_dependencies(),
        )

        save_root = Saver.get_save_root("test_exp", "test_trial", str(tmp_path))
        assert save_order == ["critic", "default"]
        assert critic.save.call_args.args[0].checkpoint_pointer_path is None
        assert actor.save.call_args.args[
            0
        ].checkpoint_pointer_path == checkpoint_pointer.latest_path(save_root)
        assert checkpoint_pointer.read_latest(save_root) is None

    def test_dump_multiple_engines_keeps_latest_when_publisher_save_fails(
        self, tmp_path
    ):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        actor = Mock()
        actor.config = SimpleNamespace(
            backend="megatron:d1", megatron=SimpleNamespace(async_save=True)
        )
        critic = Mock()
        critic.save.side_effect = RuntimeError("critic save failed")
        critic.config = SimpleNamespace(
            backend="megatron:d1", megatron=SimpleNamespace(async_save=True)
        )
        save_root = Saver.get_save_root("test_exp", "test_trial", str(tmp_path))
        _, previous = checkpoint_pointer.prepare_generation(
            save_root, 2, ["default", "critic"]
        )
        checkpoint_pointer.publish_latest(save_root, previous.to_json())

        with pytest.raises(RuntimeError, match="critic save failed"):
            handler.dump(
                {"default": actor, "critic": critic},
                self._step_info(handler),
                *self._dump_dependencies(),
            )

        assert actor.save.call_args.args[0].wait_for_async_save is True
        assert checkpoint_pointer.read_latest(save_root).global_step == 2

    def test_dump_spmd_mode_preserves_legacy_layout(self, tmp_path, monkeypatch):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        monkeypatch.setenv("AREAL_SPMD_MODE", "1")
        engine = Mock()
        engine.config = SimpleNamespace(
            backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
        )

        handler.dump(
            engine,
            self._step_info(handler),
            *self._dump_dependencies(),
        )

        save_root = Saver.get_save_root("test_exp", "test_trial", str(tmp_path))
        meta = engine.save.call_args.args[0]
        assert meta.path == Saver.get_recover_checkpoint_path(
            "test_exp", "test_trial", str(tmp_path), name="default"
        )
        assert os.path.isdir(
            os.path.join(save_root, checkpoint_pointer.LEGACY_MANIFEST_DIRNAME)
        )
        assert checkpoint_pointer.read_latest(save_root) is None

    @pytest.mark.parametrize(
        ("freq_kwargs", "num_steps", "dump_at", "expected"),
        [
            ({"freq_steps": 2}, 4, 1, [1, 3]),
            ({"freq_epochs": 2}, 16, 3, [7, 15]),
        ],
        ids=["freq_steps", "freq_epochs"],
    )
    def test_evaluator_resumed_from_dump_keeps_cadence(
        self, tmp_path, monkeypatch, freq_kwargs, num_steps, dump_at, expected
    ):
        """Trainers evaluate after the recover dump of the same step.

        The dumped evaluator state must already account for that step, or a
        resumed run replays that check and shifts the evaluation cadence.
        """
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = True
        handler.freq_ctl.state_dict.return_value = {}
        engine = Mock()
        engine.config = SimpleNamespace(
            backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
        )
        dumped = []
        monkeypatch.setattr(
            RecoverInfo, "dump", lambda info, _dir: dumped.append(info.evaluator_info)
        )
        steps_per_epoch = handler.ft_spec.steps_per_epoch

        def make_evaluator():
            config = EvaluatorConfig(
                experiment_name="test_exp",
                trial_name="test_trial",
                fileroot=str(tmp_path),
                **freq_kwargs,
            )
            return Evaluator(config, handler.ft_spec)

        def run_steps(evaluator, steps, dump_at=None):
            evaluated = []
            saver, _, stats_logger, dataloader = self._dump_dependencies()
            for global_step in steps:
                step_info = StepInfo(
                    epoch=global_step // steps_per_epoch,
                    epoch_step=global_step % steps_per_epoch,
                    global_step=global_step,
                    steps_per_epoch=steps_per_epoch,
                )
                if global_step == dump_at:
                    handler.dump(
                        engine, step_info, saver, evaluator, stats_logger, dataloader
                    )
                evaluator.evaluate(
                    lambda step=global_step: evaluated.append(step),
                    epoch=step_info.epoch,
                    step=step_info.epoch_step,
                    global_step=global_step,
                )
            return evaluated

        assert run_steps(make_evaluator(), range(num_steps)) == expected

        before_crash = run_steps(make_evaluator(), range(dump_at + 1), dump_at=dump_at)
        resumed = make_evaluator()
        resumed.load_state_dict(dumped[-1])
        after_resume = run_steps(resumed, range(dump_at + 1, num_steps))
        assert before_crash + after_resume == expected

    def test_dump_skipped_leaves_evaluator_untouched(self, tmp_path):
        handler = self._make_handler(str(tmp_path), "on")
        handler.freq_ctl = Mock()
        handler.freq_ctl.check.return_value = False
        saver, evaluator, stats_logger, dataloader = self._dump_dependencies()

        handler.dump(
            Mock(), self._step_info(handler), saver, evaluator, stats_logger, dataloader
        )

        evaluator.should_evaluate.assert_not_called()
        evaluator.state_dict.assert_not_called()

    @pytest.mark.parametrize("mode", ["on", "auto"])
    def test_load_rejects_gateway_train_controller(self, mode):
        with tempfile.TemporaryDirectory() as tmpdir:
            handler = self._make_handler(tmpdir, mode)

            with pytest.raises(NotImplementedError) as exc_info:
                handler.load(
                    self._make_gateway_controller(),
                    Mock(),
                    Mock(),
                    Mock(),
                    Mock(),
                )

            assert "GatewayTrainController" in str(exc_info.value)
            assert '`_version="v2"`' in str(exc_info.value)

    @pytest.mark.parametrize("mode", ["on", "auto"])
    def test_dump_rejects_gateway_train_controller(self, mode):
        with tempfile.TemporaryDirectory() as tmpdir:
            handler = self._make_handler(tmpdir, mode)
            step_info = StepInfo(
                epoch=0,
                epoch_step=0,
                global_step=0,
                steps_per_epoch=handler.ft_spec.steps_per_epoch,
            )

            with pytest.raises(NotImplementedError) as exc_info:
                handler.dump(
                    self._make_gateway_controller(),
                    step_info,
                    Mock(),
                    Mock(),
                    Mock(),
                    Mock(),
                )

            assert "GatewayTrainController" in str(exc_info.value)
            assert "recover.mode" in str(exc_info.value)

    @pytest.mark.parametrize("no_save_optim", [False, True])
    def test_save_checkpoint_passes_with_optim_from_config(self, no_save_optim):
        """Test that _save_checkpoint asks the engine for optimizer state
        exactly when no_save_optim is off."""
        with tempfile.TemporaryDirectory() as tmpdir:
            handler = self._make_handler(tmpdir, "auto", no_save_optim=no_save_optim)
            engine = Mock()

            handler._save_checkpoint(engine, path=os.path.join(tmpdir, "checkpoint"))

            meta = engine.save.call_args[0][0]
            assert meta.with_optim is (not no_save_optim)

    def test_save_checkpoint_passes_wait_for_async_save(self, tmp_path):
        handler = self._make_handler(str(tmp_path), "auto")
        engine = Mock()

        handler._save_checkpoint(
            engine,
            path=str(tmp_path / "checkpoint"),
            wait_for_async_save=True,
        )

        assert engine.save.call_args.args[0].wait_for_async_save is True

    @pytest.mark.parametrize("no_load_optim", [False, True])
    def test_load_checkpoint_passes_with_optim_from_config(self, no_load_optim):
        """Test that _load_checkpoint asks the engine for optimizer state
        exactly when no_load_optim is off."""
        with tempfile.TemporaryDirectory() as tmpdir:
            handler = self._make_handler(tmpdir, "auto", no_load_optim=no_load_optim)
            engine = Mock()
            # _load_checkpoint requires the checkpoint dir to exist.
            os.makedirs(
                Saver.get_recover_checkpoint_path(
                    "test_exp", "test_trial", tmpdir, name="default"
                ),
                exist_ok=True,
            )

            handler._load_checkpoint(
                engine,
                path=Saver.get_recover_checkpoint_path(
                    "test_exp", "test_trial", tmpdir, name="default"
                ),
            )

            meta = engine.load.call_args[0][0]
            assert meta.with_optim is (not no_load_optim)


class TestPPORecoverEngines:
    def test_actor_only_returns_default_engine(self):
        from areal.trainer.rl_trainer import PPOTrainer

        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.actor = Mock()
        trainer.critic = None

        assert trainer._recover_engines() == {"default": trainer.actor}

    def test_critic_is_included_with_stable_name(self):
        from areal.trainer.rl_trainer import PPOTrainer

        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.actor = Mock()
        trainer.critic = Mock()

        assert trainer._recover_engines() == {
            "default": trainer.actor,
            "critic": trainer.critic,
        }


class TestAwexRecoverRestore:
    @staticmethod
    def prepare(tmp_path, monkeypatch, async_continue=True):
        handler = TestRecoverHandler._make_handler(str(tmp_path), "on")
        info = RecoverInfo(
            last_step_info=StepInfo(
                epoch=0, epoch_step=17, global_step=17, steps_per_epoch=34
            ),
            saver_info={},
            evaluator_info={},
            stats_logger_info={},
            dataloader_info={},
            checkpoint_info={},
        )
        monkeypatch.setattr(RecoverInfo, "load", lambda _: info)
        monkeypatch.setattr(
            checkpoint_pointer,
            "resolve_checkpoint",
            lambda *_: SimpleNamespace(
                manifest="manifest",
                label="generation17",
                payloads={"default": "payload"},
                transactional=True,
            ),
        )
        events = Mock()
        handler.freq_ctl = Mock()
        monkeypatch.setattr(handler, "_load_checkpoint", events.load)
        actor = events.actor
        inference = events.inference
        inference.offload = lambda tags=None: events.offload(tags=tags)
        inference.attach_mock(create_autospec(lambda tags=None: None), "onload")
        inference.attach_mock(
            AsyncMock() if async_continue else Mock(), "continue_generation"
        )
        dataloader = Mock(sampler=None)
        return (
            handler,
            actor,
            inference,
            (Mock(), Mock(), Mock(), dataloader),
            events,
            info,
        )

    @pytest.mark.parametrize("async_continue", [False, True])
    def test_load_colocated_awex_restores_before_admission(
        self, tmp_path, monkeypatch, async_continue
    ):
        handler, actor, inference, dependencies, events, info = self.prepare(
            tmp_path, monkeypatch, async_continue
        )
        result = handler.load(
            actor,
            *dependencies,
            inference_engine=inference,
            weight_update_meta=WeightUpdateMeta(type="awex"),
            colocated_rollout=True,
        )
        assert result is info
        assert events.mock_calls == [
            call.actor.connect_engine(
                inference, actor.update_weights.call_args.args[0]
            ),
            call.inference.pause(),
            call.inference.pause_generation_sync(),
            call.offload(tags=["kv_cache"]),
            call.offload(tags=["weights"]),
            call.offload(tags=["cuda_graph"]),
            call.load(actor, path="payload", name="default"),
            call.actor.update_weights(actor.update_weights.call_args.args[0]),
            call.actor.set_version(18),
            call.inference.set_version(18),
            call.inference.abort_all_requests(),
            call.inference.onload(tags=["cuda_graph"]),
            call.inference.onload(tags=["kv_cache"]),
            call.inference.continue_generation(),
            call.inference.resume(),
        ]
        if async_continue:
            inference.continue_generation.assert_awaited_once()

    @pytest.mark.parametrize(
        "failing_method",
        [
            "load",
            "update_weights",
            "abort_all_requests",
            "onload",
            "continue_generation",
        ],
    )
    def test_load_colocated_restore_failure_keeps_admission_paused(
        self, tmp_path, monkeypatch, failing_method
    ):
        handler, actor, inference, dependencies, events, _ = self.prepare(
            tmp_path, monkeypatch
        )
        method = (
            events.load
            if failing_method == "load"
            else getattr(
                actor if failing_method == "update_weights" else inference,
                failing_method,
            )
        )
        method.side_effect = RuntimeError("restore failed")
        with pytest.raises(RuntimeError, match="restore failed"):
            handler.load(
                actor,
                *dependencies,
                inference_engine=inference,
                weight_update_meta=WeightUpdateMeta(type="awex"),
                colocated_rollout=True,
            )
        inference.resume.assert_not_called()

    @pytest.mark.parametrize("transport", ["awex", "disk"])
    def test_load_separated_update_failure_keeps_admission_paused(
        self, tmp_path, monkeypatch, transport
    ):
        handler, actor, inference, dependencies, events, _ = self.prepare(
            tmp_path, monkeypatch
        )
        actor.update_weights.side_effect = RuntimeError("transfer failed")
        with pytest.raises(RuntimeError, match="transfer failed"):
            handler.load(
                actor,
                *dependencies,
                inference_engine=inference,
                weight_update_meta=WeightUpdateMeta(type=transport),
                colocated_rollout=False,
            )
        inference.resume.assert_not_called()
        events.offload.assert_not_called()
        inference.onload.assert_not_called()


class TestAwexColocateGate:
    """The AWEX pre-transfer sequence must run only for colocated rollouts."""

    @staticmethod
    def _awex_meta():
        return Mock(type="awex")

    def test_awex_transport_without_colocation_is_not_colocate(self):
        assert not RecoverHandler._should_run_awex_colocate_transfer(
            inference_engine=Mock(),
            weight_update_meta=self._awex_meta(),
            colocated_rollout=False,
        )

    def test_awex_transport_with_colocation_is_colocate(self):
        assert RecoverHandler._should_run_awex_colocate_transfer(
            inference_engine=Mock(),
            weight_update_meta=self._awex_meta(),
            colocated_rollout=True,
        )

    @pytest.mark.parametrize("meta_type", ["disk", "xccl"])
    def test_non_awex_transport_is_never_colocate(self, meta_type):
        assert not RecoverHandler._should_run_awex_colocate_transfer(
            inference_engine=Mock(),
            weight_update_meta=Mock(type=meta_type),
            colocated_rollout=True,
        )

    def test_missing_inference_engine_is_not_colocate(self):
        assert not RecoverHandler._should_run_awex_colocate_transfer(
            inference_engine=None,
            weight_update_meta=self._awex_meta(),
            colocated_rollout=True,
        )

    def test_meta_without_type_attribute_is_not_colocate(self):
        assert not RecoverHandler._should_run_awex_colocate_transfer(
            inference_engine=Mock(),
            weight_update_meta=None,
            colocated_rollout=True,
        )


class TestColocateRolloutProtocol:
    """Engines lacking the colocate protocol must fail before any side effect."""

    def test_engine_with_full_protocol_is_accepted(self):
        engine = Mock(
            spec=[
                "pause_generation_sync",
                "offload",
                "onload",
                "abort_all_requests",
                "continue_generation",
            ]
        )
        engine.offload = lambda tags=None: None
        engine.onload = lambda tags=None: None

        RecoverHandler._require_colocate_rollout_protocol(engine)

    def test_engine_without_pause_generation_sync_is_rejected(self):
        engine = Mock(spec=["offload"])
        engine.offload = lambda tags=None: None

        with pytest.raises(NotImplementedError) as exc_info:
            RecoverHandler._require_colocate_rollout_protocol(engine)

        assert "pause_generation_sync" in str(exc_info.value)

    def test_engine_with_untagged_offload_is_rejected(self):
        engine = Mock(spec=["pause_generation_sync", "offload"])
        engine.offload = lambda: None

        with pytest.raises(NotImplementedError) as exc_info:
            RecoverHandler._require_colocate_rollout_protocol(engine)

        assert "tags" in str(exc_info.value)


@pytest.mark.parametrize("colocated", [True, False])
@pytest.mark.parametrize("failure", [None, "load", "update"])
def test_recover_awex_restores_generation_only_after_success(
    tmp_path, monkeypatch, colocated, failure
):
    handler = TestRecoverHandler._make_handler(str(tmp_path), "on")
    handler.freq_ctl = Mock()
    handler.freq_ctl.state_dict.return_value = {}
    engine = Mock()
    engine.config = SimpleNamespace(
        backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
    )
    dependencies = TestRecoverHandler._dump_dependencies()
    handler.dump(engine, TestRecoverHandler._step_info(handler), *dependencies)
    events = Mock()
    events.attach_mock(engine, "actor")
    rollout = Mock()
    rollout.offload = create_autospec(lambda tags=None: None)
    rollout.onload = create_autospec(lambda tags=None: None)
    # A real coroutine verifies that the engine is resumed, not merely created.
    rollout.continue_generation = AsyncMock()
    events.attach_mock(rollout, "rollout")
    load = Mock()
    events.attach_mock(load, "load")
    monkeypatch.setattr(handler, "_load_checkpoint", load)
    if failure == "load":
        load.side_effect = RuntimeError("checkpoint load failed")
    elif failure == "update":
        engine.update_weights.side_effect = RuntimeError("weight update failed")
    meta = Mock(type="awex")
    kwargs = dict(
        inference_engine=rollout, weight_update_meta=meta, colocated_rollout=colocated
    )
    if failure:
        with pytest.raises(RuntimeError, match="failed"):
            handler.load(engine, *dependencies, **kwargs)
        rollout.onload.assert_not_called()
        rollout.continue_generation.assert_not_awaited()
        rollout.resume.assert_not_called()
        return
    handler.load(engine, *dependencies, **kwargs)
    if not colocated:
        rollout.onload.assert_not_called()
        rollout.continue_generation.assert_not_awaited()
        return
    calls = events.mock_calls
    before = [
        call.rollout.pause(),
        call.rollout.pause_generation_sync(),
        call.rollout.offload(tags=["kv_cache"]),
        call.rollout.offload(tags=["weights"]),
        call.rollout.offload(tags=["cuda_graph"]),
    ]
    after = [
        call.actor.update_weights(meta.with_version.return_value),
        call.actor.set_version(4),
        call.rollout.set_version(4),
        call.rollout.abort_all_requests(),
        call.rollout.onload(tags=["cuda_graph"]),
        call.rollout.onload(tags=["kv_cache"]),
        call.rollout.continue_generation(),
        call.rollout.resume(),
    ]
    load_index = next(i for i, c in enumerate(calls) if c[0] == "load")
    assert calls[load_index - len(before) : load_index] == before
    assert calls[load_index + 1 :] == after
    rollout.continue_generation.assert_awaited_once()


@pytest.mark.parametrize(
    "missing", ["onload", "abort_all_requests", "continue_generation"]
)
def test_colocate_recovery_missing_restore_method_rejected(missing):
    methods = [
        "pause_generation_sync",
        "offload",
        "onload",
        "abort_all_requests",
        "continue_generation",
    ]
    engine = Mock(spec=[method for method in methods if method != missing])
    engine.offload = lambda tags=None: None
    if missing != "onload":
        engine.onload = lambda tags=None: None
    with pytest.raises(NotImplementedError, match=missing):
        RecoverHandler._require_colocate_rollout_protocol(engine)
