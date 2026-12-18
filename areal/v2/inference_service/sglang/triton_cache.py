# SPDX-License-Identifier: Apache-2.0
"""Reuse completed Triton compilation groups across replicas in the same job."""

import os
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from triton.runtime.cache import FileCacheManager


class ReplicaCacheManager(FileCacheManager):
    def __init__(self, key, override=False, dump=False):
        super().__init__(key, override=override, dump=dump)
        self.shared = None
        if not (override or dump):
            if Path(key).name != key:
                raise ValueError("Invalid Triton cache key")
            self.shared = Path(os.environ["AREAL_TRITON_ARTIFACTS"]) / key

    def _archive(self, filename):
        if Path(filename).name != filename:
            raise ValueError("Invalid Triton group name")
        return self.shared / (filename + ".zip")

    def put_group(self, filename, group):
        result = super().put_group(filename, group)
        if self.shared is not None:
            archive = self._archive(filename)
            if not archive.exists():
                self.shared.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=self.shared) as tmp:
                    with ZipFile(tmp, "w", compression=ZIP_STORED) as bundle:
                        for name, path in group.items():
                            bundle.write(path, arcname=name)
                    tmp.flush()
                    try:
                        os.link(tmp.name, archive)
                    except FileExistsError:
                        pass  # Another rank finished the same compilation.
        return result

    def get_group(self, filename):
        group = super().get_group(filename)
        if group or self.shared is None:
            return group
        archive = self._archive(filename)
        try:
            bundle = ZipFile(archive)
        except FileNotFoundError:
            return None
        with bundle:
            group = {}
            for name in bundle.namelist():
                if Path(name).name != name:
                    raise ValueError("Invalid compiled artifact name")
                group[name] = self.put(bundle.read(name), name)
        # Triton manifests contain absolute node-local paths.
        super().put_group(filename, group)
        return group
