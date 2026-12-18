# SPDX-License-Identifier: Apache-2.0

"""Build and load optional native replay kernels for the standalone simulator."""

import fcntl
import hashlib
import os
import shutil
import sys
import sysconfig
from importlib.metadata import version
from importlib.util import spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

MODULES = (
    "areal.elastic.replay.simulator",
    "areal.elastic.replay.sglang_sim",
    "areal.elastic.replay.objective",
    "areal.elastic.modeling.contracts",
    "areal.elastic.modeling.architecture",
    "areal.elastic.modeling.cost.actor",
    "areal.elastic.modeling.cost.packing",
    "areal.elastic.modeling.cost.rollout",
)


def _build(sources, directory):
    from Cython.Build import cythonize
    from setuptools import Distribution, Extension

    extensions = cythonize(
        [Extension(name, [str(path)]) for name, path in sources.items()],
        build_dir=str(directory / "generated"),
        compiler_directives={
            "language_level": 3,
            "annotation_typing": False,
            "infer_types": False,
        },
        quiet=True,
    )
    build = Distribution({"ext_modules": extensions}).get_command_obj("build_ext")
    build.build_lib = str(directory / "lib")
    build.build_temp = str(directory / "build")
    build.parallel = len(extensions)
    build.ensure_finalized()
    build.run()


def enable_cython(repo: Path):
    sources = {
        name: repo.joinpath(*name.split(".")).with_suffix(".py") for name in MODULES
    }
    if shutil.which("c++"):
        name = "areal.elastic.replay.capacity_replica"
        sources[name] = repo.joinpath(*name.split(".")).with_suffix(".pyx")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(f"{version('Cython')}:{sysconfig.get_platform()}:{suffix}".encode())
    for path in sources.values():
        digest.update(path.read_bytes())
    cache = Path(__file__).parent / "__pycache__" / "cython"
    dest = cache / digest.hexdigest()
    if not dest.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not dest.is_dir():
                print("Building Cython replay kernels...", file=sys.stderr, flush=True)
                with TemporaryDirectory(dir=cache) as temp:
                    _build(sources, Path(temp))
                    os.rename(Path(temp) / "lib", dest)

    class ReplayExtensions:
        def find_spec(self, fullname, path=None, target=None):
            if fullname in sources:
                return spec_from_file_location(
                    fullname, dest.joinpath(*fullname.split(".")).with_suffix(suffix)
                )
            return None

    sys.meta_path.insert(0, ReplayExtensions())
