# SPDX-License-Identifier: Apache-2.0

import types

import pytest

from areal.utils import name_resolve


class _FakeEtcd3Client:
    """In-memory stand-in for the subset of ``etcd3.Etcd3Client`` used here."""

    def __init__(self, **kwargs):
        self.store: dict[str, bytes] = {}

    def get(self, key):
        return self.store.get(key), None

    def put(self, key, value, lease=None):
        self.store[key] = value

    def delete(self, key):
        return self.store.pop(key, None) is not None

    def get_prefix(self, prefix):
        # etcd range queries match raw byte prefixes, not path components.
        for key, value in sorted(self.store.items()):
            if key.startswith(prefix):
                yield value, types.SimpleNamespace(key=key.encode("utf-8"))

    def lease(self, ttl):
        return types.SimpleNamespace(id=1, refresh=lambda: None)

    def close(self):
        pass


@pytest.fixture
def repo(monkeypatch):
    monkeypatch.setattr(
        name_resolve,
        "etcd3",
        types.SimpleNamespace(client=lambda **kwargs: _FakeEtcd3Client(**kwargs)),
    )
    repo = name_resolve.Etcd3NameRecordRepository(host="localhost", port=2379)
    repo.add("user/exp/trial1/gen_servers/0", "10.0.0.1:1000")
    repo.add("user/exp/trial10/gen_servers/0", "10.0.0.2:2000")
    repo.add("user/exp/trial1", "root")
    yield repo
    repo._keepalive_running = False


def test_etcd3_subtree_queries_respect_path_boundaries(repo):
    assert repo.get_subtree("user/exp/trial1") == ["10.0.0.1:1000", "root"]
    assert repo.find_subtree("user/exp/trial1/") == [
        "user/exp/trial1",
        "user/exp/trial1/gen_servers/0",
    ]
    assert repo.get_subtree("user/exp") == [
        "10.0.0.1:1000",
        "10.0.0.2:2000",
        "root",
    ]


def test_etcd3_clear_subtree_keeps_sibling_trials(repo):
    repo.clear_subtree("user/exp/trial1")

    assert repo.find_subtree("user/exp") == ["user/exp/trial10/gen_servers/0"]
    assert repo.get("user/exp/trial10/gen_servers/0") == "10.0.0.2:2000"
