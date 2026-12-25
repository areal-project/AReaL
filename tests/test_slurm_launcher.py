# SPDX-License-Identifier: Apache-2.0

from unittest import mock

from areal.infra.launcher.slurm import SlurmLauncher


def _submit_and_read_script(tmp_path, env_vars, count=2, nodes=2):
    launcher = SlurmLauncher(
        experiment_name="exp",
        trial_name="trial",
        fileroot=str(tmp_path),
        container_type="none",
    )
    with (
        mock.patch(
            "areal.infra.launcher.slurm.subprocess.check_output",
            return_value=b"Submitted batch job 123",
        ),
        mock.patch.object(SlurmLauncher, "_update_all"),
    ):
        launcher.submit_array(
            job_name="trainer",
            cmd=["echo hi"] * count,
            count=count,
            nodes=nodes,
            n_gpus_per_node=8,
            cpus_per_task=4,
            mem_per_task=1024,
            container_image="unused",
            srun_additional_args="--mpi=pmi2",
            env_vars=env_vars,
        )
    with open(launcher.sbatch_path_of("trainer")) as f:
        return f.read()


def test_export_flags_do_not_accumulate_across_tasks(tmp_path):
    script = _submit_and_read_script(
        tmp_path, env_vars=[{"RANK": "0"}, {"RANK": "1"}], count=2, nodes=2
    )
    task_lines = [line for line in script.splitlines() if line.startswith("srun ")]
    assert len(task_lines) == 2
    assert task_lines[0].count("--export=") == 1
    assert "--export=RANK=0" in task_lines[0]
    assert task_lines[1].count("--export=") == 1
    assert "--export=RANK=1" in task_lines[1]


def test_helper_sruns_do_not_inherit_task_exports(tmp_path):
    script = _submit_and_read_script(
        tmp_path, env_vars={"FOO": "bar"}, count=2, nodes=2
    )
    helper_lines = [
        line for line in script.splitlines() if "srun " in line and "--mem=10M" in line
    ]
    assert helper_lines
    for line in helper_lines:
        assert "--mpi=pmi2" in line
        assert "--export=" not in line
