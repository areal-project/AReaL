# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from copy import copy, deepcopy
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

import torch

from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.utils import logging
from areal.utils.environ import envs

logger = logging.getLogger("OpenAICache")

# Debug-only: dumping mismatched parent/child messages is OFF by default because
# the payloads can contain full conversations. Set the dump dir env var to opt in.
_MISMATCH_DUMP_DIR_ENV = envs.AREAL_OPENAI_CACHE_MISMATCH_DUMP_DIR.name
_MISMATCH_DUMP_LIMIT_ENV = envs.AREAL_OPENAI_CACHE_MISMATCH_DUMP_LIMIT.name
_DEFAULT_MISMATCH_DUMP_LIMIT = envs.AREAL_OPENAI_CACHE_MISMATCH_DUMP_LIMIT.default


@runtime_checkable
class PrefixMatcher(Protocol):
    """Protocol for custom message prefix matching functions."""

    def __call__(self, a: list[dict], b: list[dict]) -> bool: ...


def default_prefix_matcher(a: list[dict], b: list[dict]) -> bool:
    """Default exact prefix matcher: ``b[:len(a)] == a``."""
    if len(a) > len(b):
        return False
    return b[: len(a)] == a


def _filled_reward_tensor(
    tensors: dict[str, Any], field: str, reward: float
) -> torch.Tensor:
    template = tensors.get(field)
    if template is None:
        other_field = "original_rewards" if field == "rewards" else "rewards"
        template = tensors.get(other_field)
    if template is not None:
        dtype = template.dtype if template.is_floating_point() else torch.float32
        return torch.full_like(template, reward, dtype=dtype)
    input_ids = tensors.get("input_ids")
    if input_ids is not None:
        return torch.full((input_ids.shape[0],), float(reward), device=input_ids.device)
    return torch.tensor([float(reward)])


def _is_empty_assistant_output(row: InteractionWithTokenLogpReward) -> bool:
    """Return True when response_parse recorded an empty, non-malformed reply."""
    facts = (row.metadata or {}).get("response_parse")
    return (
        isinstance(facts, dict)
        and not facts.get("tool_call_parse_failed", False)
        and not facts.get("has_content", True)
        and not facts.get("has_tool_calls", True)
    )


def _has_reward(row: InteractionWithTokenLogpReward) -> bool:
    return (
        row.reward is not None
        or row.original_reward is not None
        or row.rollout_reward is not None
        or row.token_rewards is not None
    )


def _independent_unscored(
    rows: dict[str, InteractionWithTokenLogpReward],
    *,
    pending_only: bool,
) -> set[str]:
    """Unfinished requests have no response ID yet, so check parents by identity."""
    candidates = {
        id(row): key
        for key, row in rows.items()
        if (not pending_only or row.output_message_list is None)
        and row.parent is None
        and not _has_reward(row)
    }
    if candidates:
        for row in rows.values():
            if row.parent is not None:
                candidates.pop(id(row.parent), None)
    return set(candidates.values())


class ExportValidationError(ValueError):
    """A caller can correct this export request before rewards are modified."""


class InteractionCache(OrderedDict[str, InteractionWithTokenLogpReward]):
    def __init__(
        self,
        *args,
        session_id: str = "unknown",
        prefix_matcher: PrefixMatcher
        | Callable[[list[dict], list[dict]], bool]
        | None = None,
        **kwargs,
    ):
        self._match_fail_count = 0
        self._session_id = session_id
        self._prefix_matcher: Callable[[list[dict], list[dict]], bool] = (
            prefix_matcher if prefix_matcher is not None else default_prefix_matcher
        )
        self._lock = threading.RLock()
        super().__init__(*args, **kwargs)
        self._apply_reward_discount_called = False
        self._total_reward = 0.0
        self._last_reward_id: str | None = None
        self._task_reward_id: str | None = None
        self._task_interactions: dict[str, InteractionWithTokenLogpReward] | None = None
        self._frozen_placeholders: set[str] = set()

    def __deepcopy__(self, memo):
        """Allow deep-copy of the empty cache.

        ``threading.Lock`` cannot be deep-copied.  Controllers that hold
        an ``InteractionCache`` (e.g. ``ChatTracer``) are cloned via
        ``Controller.clone()`` (``copy.deepcopy``).  The cache must be
        empty at clone time; a non-empty cache indicates a bug in the
        caller.
        """
        assert len(self) == 0, (
            f"InteractionCache must be empty when deep-copied, but has {len(self)} items"
        )
        new = InteractionCache(
            session_id=self._session_id,
            prefix_matcher=self._prefix_matcher,
        )
        memo[id(self)] = new
        return new

    @property
    def last_interaction_id(self) -> str:
        return next(reversed(self))

    @property
    def total_reward(self) -> float:
        return self._total_reward

    @property
    def reward_discount_applied(self) -> bool:
        """Whether scalar rewards have already been propagated backward."""
        return self._apply_reward_discount_called

    def set_reward(self, interaction_id: str, reward: float) -> None:
        """Set reward for a specific completion/response by its ID."""
        with self._lock:  # usually no need to lock, but just in case
            interaction = self[interaction_id]
            self._total_reward -= interaction.reward or 0.0
            interaction.reward = reward
            tensors = interaction._cache
            if tensors is not None:
                original_reward = (
                    interaction.original_reward
                    if interaction.original_reward is not None
                    else reward
                )
                tensors["rewards"] = _filled_reward_tensor(tensors, "rewards", reward)
                tensors["original_rewards"] = _filled_reward_tensor(
                    tensors, "original_rewards", original_reward
                )
            self._total_reward += reward

    @classmethod
    def from_dict(
        cls,
        items: dict[str, InteractionWithTokenLogpReward],
        *,
        session_id: str = "unknown",
    ) -> Self:
        """Create a cache view over already-linked interaction objects."""
        cache = cls(session_id=session_id)
        for key, value in items.items():
            OrderedDict.__setitem__(cache, key, value)
        return cache

    @classmethod
    def clone_chain(
        cls,
        leaf: InteractionWithTokenLogpReward,
        *,
        session_id: str = "unknown",
    ) -> tuple[Self, InteractionWithTokenLogpReward]:
        """Clone one root-to-leaf path into an isolated cache.

        A branched interaction tree shares ancestor objects. Process rewards may
        depend on branch-local tool results, so scoring those shared objects in
        place would make branches overwrite or accumulate into each other. This
        method makes a shallow copy of every interaction on one path, rewires the
        copied parent chain, isolates mutable scorer inputs, and clears tensor
        caches so later reward updates are reflected during tensorization. Model
        response and API response objects remain shared and must be treated as
        read-only.
        """
        reversed_chain: list[tuple[str, InteractionWithTokenLogpReward]] = []
        seen_objects: set[int] = set()
        seen_interaction_ids: set[str] = set()
        current: InteractionWithTokenLogpReward | None = leaf
        while current is not None:
            object_id = id(current)
            if object_id in seen_objects:
                raise ValueError("Interaction parent chain contains a cycle")
            seen_objects.add(object_id)

            interaction_id = current.interaction_id
            if interaction_id is None:
                raise ValueError("Interaction parent chain contains an ID-less turn")
            if interaction_id in seen_interaction_ids:
                raise ValueError(
                    f"Interaction parent chain contains duplicate ID {interaction_id!r}"
                )
            seen_interaction_ids.add(interaction_id)
            reversed_chain.append((interaction_id, current))
            current = current.parent

        cache = cls(session_id=session_id)
        cloned_parent: InteractionWithTokenLogpReward | None = None
        for interaction_id, source in reversed(reversed_chain):
            cloned = copy(source)
            cloned.parent = cloned_parent
            cloned._cache = None
            cloned.messages = deepcopy(source.messages)
            cloned.output_message_list = deepcopy(source.output_message_list)
            cloned.input_data = deepcopy(source.input_data)
            if source.token_rewards is not None:
                cloned.token_rewards = source.token_rewards.detach().clone()
            OrderedDict.__setitem__(cache, interaction_id, cloned)
            cloned_parent = cloned

        assert cloned_parent is not None
        return cache, cloned_parent

    def freeze_task_interactions(self) -> int:
        """Pin the first task boundary, including an empty session, without copying tensors."""
        with self._lock:
            if self._task_interactions is None:
                self._task_interactions = dict(self)
                self._frozen_placeholders = _independent_unscored(
                    self._task_interactions, pending_only=True
                )
            return len(self._task_interactions)

    def set_last_reward(
        self, reward: float, *, final_task_reward: bool = False
    ) -> None:
        """Bind a final score to the task tail even on delayed writes or retries."""
        with self._lock:
            if final_task_reward:
                self.freeze_task_interactions()
                task = self._task_interactions
                assert task is not None
                interaction_id = next(reversed(task))
                if self.get(interaction_id) is not task[interaction_id]:
                    raise ValueError("Final task response is no longer available")
            else:
                interaction_id = self.last_interaction_id
            self.set_reward(interaction_id, reward)
            self._last_reward_id = interaction_id
            if final_task_reward:
                self._task_reward_id = interaction_id

    def terminal_reward_id(self, *, episode_reward: float | None) -> str | None:
        """Legacy episode exports identify the terminal via set_last_reward."""
        if self._task_reward_id is not None:
            return self._task_reward_id
        return self._last_reward_id if episode_reward is not None else None

    def task_export_view(self) -> Self | None:
        """Isolate a proxy task before retry filtering, discounting or PRM.

        The first of final scoring and session end fixes membership. Independent
        unscored requests still pending then cannot join by finishing later.
        New continuations or scored branches outside the snapshot are ambiguous.
        """
        with self._lock:
            task = self._task_interactions
            retained = {}
            for key, row in self.items():
                if task is None or key in task:
                    if task is not None and row is not task[key]:
                        return None
                    retained[key] = row
                    continue
                if (
                    row.parent is not None and row.parent.interaction_id in task
                ) or _has_reward(row):
                    return None
            if task is not None and len(retained) != len(task):
                # Prompt preparation can fail and delete a pending request after
                # freeze. The snapshot shares mutable rows, so check both times.
                missing = task.keys() - retained.keys()
                if (
                    self._task_reward_id in missing
                    or self._last_reward_id in missing
                    or not missing <= self._frozen_placeholders
                    or not missing <= _independent_unscored(task, pending_only=True)
                ):
                    return None
            if self._frozen_placeholders:
                # A late completion mutates the original placeholder in place.
                # Exclude it before retry pruning and episode reward assignment.
                independent = _independent_unscored(retained, pending_only=False)
                for key in self._frozen_placeholders & independent:
                    if retained[key].output_message_list is not None:
                        del retained[key]
            # Retry pruning must not remove live entries if export validation
            # fails and the caller retries with a different style.
            view = self.from_dict(retained, session_id=self._session_id)
            view._prefix_matcher = self._prefix_matcher
            view._last_reward_id = self._last_reward_id
            view._task_reward_id = self._task_reward_id
            view._apply_reward_discount_called = self._apply_reward_discount_called
            view._total_reward = self._total_reward
            return view

    def reset_task_reward(
        self, retained: dict[str, InteractionWithTokenLogpReward]
    ) -> bool:
        """Zero a uniquely identified, retained task response before discounting."""
        with self._lock:
            target = self._task_reward_id
            if (
                target is None
                or target not in retained
                or self.reward_discount_applied
                or any(
                    row.rollout_reward not in (None, 0.0) for row in retained.values()
                )
            ):
                return False
            self.set_reward(target, 0.0)
            self[target].rollout_reward = 0.0
            return True

    def assign_episode_reward(
        self,
        reward: float,
        *,
        deduplicate_shared_ancestors: bool = False,
        terminal_id: str | None = None,
    ) -> bool:
        """Score exported concat segments and report episode scope.

        Call only on a view of exported leaves, before tensor serialization.
        This is an explicit opt-in for agents with episode-level rewards, such
        as tasks whose context compaction creates multiple chains. By default
        shared ancestry or explicit process/branch rewards retain their strict
        semantics and reject ambiguous graphs. When
        ``deduplicate_shared_ancestors`` is enabled, shared ancestors across
        exported leaves are assigned to a single owner leaf and masked to
        ``loss_mask=0`` in sibling leaves so every generated turn trains once.
        Return whether the graph supports episode-level response validation,
        including when every leaf already has a score.
        """
        if not math.isfinite(reward):
            raise ValueError("Episode reward must be finite")
        restored = sum(leaf.reward is None for leaf in self.values())
        rejection = (
            self._episode_reward_rejection(reward, allow_shared_ancestor=True)
            if deduplicate_shared_ancestors
            else self._episode_reward_rejection(reward)
        )
        if not restored:
            if rejection is None and deduplicate_shared_ancestors:
                self.mask_shared_ancestors(terminal_id=terminal_id)
            return rejection is None

        if rejection is not None:
            reason, leaf_id, interaction_id = rejection
            logger.warning(
                "Session %s has ambiguous or explicitly scored branches; "
                "leaving missing rewards unchanged. "
                "reason=%s leaf=%s interaction=%s exported_leaves=%d",
                self._session_id,
                reason,
                str(leaf_id)[:80],
                str(interaction_id)[:80],
                len(self),
            )
            return False

        if deduplicate_shared_ancestors:
            self.mask_shared_ancestors(terminal_id=terminal_id)

        for interaction_id, leaf in self.items():
            self.set_reward(interaction_id, reward)
            leaf.rollout_reward = reward
        logger.info(
            "Session %s assigned its episode reward to %d unscored concat "
            "segments (%d total); retaining one logical rollout.",
            self._session_id,
            restored,
            len(self),
        )

        return True

    def mask_shared_ancestors(self, *, terminal_id: str | None = None) -> int:
        """Assign each shared ancestor to one owner leaf and mask it on siblings.

        Ownership prefers the terminal leaf, then deeper chains, then earlier
        commit order (so equal-depth pre-compaction main leaves own the shared
        prefix while reactive-compaction summary forks only train their own
        output tokens). Returns the number of leaves with masked ancestors.
        """
        entries: list[tuple[int, str, InteractionWithTokenLogpReward, list[str]]] = []
        for commit_idx, (leaf_id, leaf) in enumerate(self.items()):
            chain_ids: list[str] = []
            current: InteractionWithTokenLogpReward | None = leaf
            seen_objects: set[int] = set()
            while current is not None:
                obj_id = id(current)
                if obj_id in seen_objects:
                    raise ValueError("Interaction parent chain contains a cycle")
                seen_objects.add(obj_id)
                if current.interaction_id is None:
                    raise ValueError(
                        "Interaction parent chain contains an ID-less turn"
                    )
                chain_ids.append(current.interaction_id)
                current = current.parent
            chain_ids.reverse()
            entries.append((commit_idx, leaf_id, leaf, chain_ids))

        entries.sort(
            key=lambda item: (
                item[1] == terminal_id,
                len(item[3]),
                -item[0],
            ),
            reverse=True,
        )

        owned_ids: set[str] = set()
        masked_leaf_count = 0
        for _, leaf_id, leaf, chain_ids in entries:
            masked = frozenset(
                node_id for node_id in chain_ids[:-1] if node_id in owned_ids
            )
            owned_ids.update(chain_ids)
            if masked:
                masked_leaf_count += 1
            if leaf.masked_ancestor_ids != masked:
                leaf.masked_ancestor_ids = masked
                if leaf.model_response is not None:
                    leaf._cache = None

        if masked_leaf_count:
            logger.info(
                "Session %s deduplicated shared ancestors across %d/%d concat leaves.",
                self._session_id,
                masked_leaf_count,
                len(entries),
            )
        return masked_leaf_count

    def _episode_reward_rejection(
        self,
        reward: float,
        *,
        allow_shared_ancestor: bool = False,
    ) -> tuple[str, str | None, str | None] | None:
        """Identify an unsafe branch without logging messages or image payloads."""
        seen_ids: dict[str, int] = {}
        for leaf in self.values():
            current = leaf
            path_objects: set[int] = set()
            while current is not None:
                interaction_id = current.interaction_id
                object_id = id(current)
                reason = None
                if object_id in path_objects:
                    reason = "cycle"
                elif interaction_id is None:
                    reason = "missing_id"
                elif interaction_id in seen_ids:
                    if seen_ids[interaction_id] != object_id:
                        reason = "duplicate_id"
                    elif not allow_shared_ancestor:
                        reason = "shared_ancestor"
                    else:
                        # Ancestor was already validated on an earlier leaf.
                        break
                elif current.output_message_list is None:
                    reason = "incomplete"
                elif current.chat_template_type != "concat":
                    reason = "non_concat"
                if reason is not None:
                    return reason, leaf.interaction_id, interaction_id
                if current.token_rewards is not None:
                    return "token_rewards", leaf.interaction_id, interaction_id
                if current is not leaf and current.reward is not None:
                    return "ancestor_reward", leaf.interaction_id, interaction_id
                for name in ("reward", "original_reward", "rollout_reward"):
                    score = getattr(current, name)
                    if score is not None and score != reward:
                        return f"{name}_conflict", leaf.interaction_id, interaction_id
                seen_ids[interaction_id] = object_id
                path_objects.add(object_id)
                current = current.parent
        return None

    def _invalidate_tensor_caches_from(
        self, interaction: InteractionWithTokenLogpReward
    ) -> None:
        """Invalidate one interaction and every descendant present in this cache."""
        children: dict[int, list[InteractionWithTokenLogpReward]] = defaultdict(list)
        for candidate in self.values():
            if candidate.parent is not None:
                children[id(candidate.parent)].append(candidate)

        pending = [interaction]
        visited: set[int] = set()
        while pending:
            candidate = pending.pop()
            candidate_id = id(candidate)
            if candidate_id in visited:
                continue
            visited.add(candidate_id)
            candidate._cache = None
            pending.extend(children.get(candidate_id, ()))

    @staticmethod
    def _normalize_token_rewards(
        interaction: InteractionWithTokenLogpReward,
        token_rewards: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(token_rewards, torch.Tensor):
            raise TypeError(
                "token_rewards must be a torch.Tensor, got "
                f"{type(token_rewards).__name__}"
            )
        normalized = token_rewards.detach().to(device="cpu", dtype=torch.float32)
        if interaction.model_response is not None:
            expected_shape = torch.Size((interaction.model_response.output_len,))
            if normalized.shape != expected_shape:
                raise ValueError(
                    "token_rewards shape mismatch: expected "
                    f"{tuple(expected_shape)}, got {tuple(normalized.shape)}"
                )
        if not torch.isfinite(normalized).all().item():
            raise ValueError("token_rewards must contain only finite values")
        return normalized

    def set_token_rewards(
        self, interaction_id: str, token_rewards: torch.Tensor
    ) -> None:
        """Replace dense rewards aligned with one turn's output tokens."""
        with self._lock:
            interaction = self[interaction_id]
            interaction.token_rewards = self._normalize_token_rewards(
                interaction, token_rewards
            ).clone()
            self._invalidate_tensor_caches_from(interaction)

    def add_token_rewards(
        self, interaction_id: str, token_rewards: torch.Tensor
    ) -> None:
        """Add a scorer contribution to one turn's dense token rewards."""
        with self._lock:
            interaction = self[interaction_id]
            addend = self._normalize_token_rewards(interaction, token_rewards)
            if interaction.token_rewards is None:
                interaction.token_rewards = addend.clone()
            else:
                if interaction.token_rewards.shape != addend.shape:
                    raise ValueError(
                        "token_rewards shape mismatch: existing "
                        f"{tuple(interaction.token_rewards.shape)} vs new "
                        f"{tuple(addend.shape)}"
                    )
                existing = interaction.token_rewards.detach().to(
                    device="cpu", dtype=torch.float32
                )
                combined = existing + addend
                if not torch.isfinite(combined).all().item():
                    raise ValueError("combined token_rewards must remain finite")
                interaction.token_rewards = combined
            self._invalidate_tensor_caches_from(interaction)

    def _find_retry_orphan_ids(self) -> set[str]:
        """Identify retry-orphan completions/responses.

        Among a group of interactions sharing identical input messages
        (deep-equal), an entry is a retry orphan when it was not the one the
        agent actually consumed:

          1) If the group contains an entry with children (a later turn
             adopted it as parent), that entry is the consumed completion and
             every childless sibling is an orphan.
          2) If the whole group is childless (the session ended right after a
             retry, before any later turn could establish parentage), the tree
             cannot disambiguate. Fall back to generation time: keep the entry
             with the largest ``created_at`` (most likely the retry) and treat
             the earlier duplicates as orphans, so the consumed completion is
             not lost.

        This pattern is produced when the upstream Agent SDK times out
        waiting for a response, retries the same request, and the proxy
        records both the orphaned (never-delivered) completion and the
        retry. The retry's output is what the agent actually saw and
        continued from, while the orphan dangles as a leaf.
        """
        # Build has_children set from parent pointers wired up at __setitem__.
        has_children: set[str] = set()
        for entry in self.values():
            if entry.parent is not None:
                pid = entry.parent.interaction_id
                if pid is not None:
                    has_children.add(pid)

        # Group entries by hashed input messages, preserving insertion order.
        groups: dict[str, list[str]] = defaultdict(list)
        for cid, entry in self.items():
            if entry.messages is None:
                continue
            try:
                serialized = json.dumps(
                    entry.messages, sort_keys=True, default=str
                ).encode("utf-8")
            except (TypeError, ValueError):
                continue
            digest = hashlib.sha1(serialized).hexdigest()
            groups[digest].append(cid)

        orphan_ids: set[str] = set()
        for cids in groups.values():
            if len(cids) < 2:
                continue
            # Confirm the group is actually message-equal (hash collisions are
            # astronomically unlikely but the cost of confirming is trivial).
            ref_msgs = self[cids[0]].messages
            if any(self[c].messages != ref_msgs for c in cids[1:]):
                continue
            leaves = [c for c in cids if c not in has_children]
            if len(leaves) < len(cids):
                # At least one duplicate has a child: the tree tells us which
                # entry was actually consumed (a later turn adopted it as
                # parent), so every childless sibling is an orphan.
                orphan_ids.update(leaves)
            else:
                # The whole group is leaves. This happens when the session
                # ends right after a retry, before any later turn could adopt
                # the real completion as a parent. The tree can no longer
                # distinguish orphan from retry, so fall back to generation
                # time: keep the most recently created entry (most likely the
                # retry the agent consumed) and drop the earlier duplicates.
                # Tie-break on insertion order so a coarse (second-resolution)
                # or missing created_at still keeps the latest deterministically.
                order = {c: i for i, c in enumerate(cids)}
                survivor = max(
                    cids,
                    key=lambda c: (
                        self[c].created_at
                        if self[c].created_at is not None
                        else float("-inf"),
                        order[c],
                    ),
                )
                orphan_ids.update(c for c in cids if c != survivor)

        # Second pass: prune abandoned empty-output sibling leaves (for example
        # max_tokens reasoning truncations with no content or tool calls that
        # the agent discarded and retried with a continuation prompt under the
        # same parent). Never prune malformed tool calls, scored entries, or
        # the recorded terminal task response.
        protected_ids = {
            cid
            for cid in (self._task_reward_id, self._last_reward_id)
            if cid is not None
        }
        insertion_order = {cid: idx for idx, cid in enumerate(self.keys())}
        siblings_by_parent: dict[str, list[str]] = defaultdict(list)
        root_entries: list[str] = []
        for cid, entry in self.items():
            if cid in orphan_ids:
                continue
            if entry.parent is not None and entry.parent.interaction_id is not None:
                siblings_by_parent[entry.parent.interaction_id].append(cid)
            elif entry.parent is None:
                root_entries.append(cid)

        for siblings in siblings_by_parent.values():
            if len(siblings) < 2:
                continue
            empty_leaves = [
                c
                for c in siblings
                if c not in has_children
                and c not in protected_ids
                and not _has_reward(self[c])
                and _is_empty_assistant_output(self[c])
            ]
            if not empty_leaves:
                continue
            if len(empty_leaves) < len(siblings):
                orphan_ids.update(empty_leaves)
            else:
                survivor = max(
                    empty_leaves,
                    key=lambda c: (
                        self[c].created_at
                        if self[c].created_at is not None
                        else float("-inf"),
                        insertion_order[c],
                    ),
                )
                orphan_ids.update(c for c in empty_leaves if c != survivor)

        # Same rule for turn-0 empty outputs followed by a continuation root
        # whose messages strictly extend the abandoned turn's input messages.
        if len(root_entries) >= 2:
            for cid in root_entries:
                if (
                    cid in has_children
                    or cid in protected_ids
                    or _has_reward(self[cid])
                    or not _is_empty_assistant_output(self[cid])
                    or not self[cid].messages
                ):
                    continue
                if any(
                    other != cid
                    and other not in orphan_ids
                    and self[other].messages
                    and len(self[other].messages) > len(self[cid].messages)
                    and self._prefix_matcher(self[cid].messages, self[other].messages)
                    for other in root_entries
                ):
                    orphan_ids.add(cid)

        return orphan_ids

    def drop_retry_orphans(self) -> list[str]:
        """Remove retry-orphan entries in place; return the dropped IDs.

        Must be called BEFORE :meth:`apply_reward_discount`, otherwise the
        orphan rewards have already polluted the discounted chain.

        Acquires ``self._lock`` for the find-and-delete so it stays consistent
        with concurrent :meth:`set_reward` / insertion, and decrements
        ``self._total_reward`` by each dropped entry's reward to keep the
        running total accurate.
        """
        if self._apply_reward_discount_called:
            raise RuntimeError(
                "drop_retry_orphans must be called BEFORE apply_reward_discount."
            )
        with self._lock:
            orphan_ids = self._find_retry_orphan_ids()
            for oid in orphan_ids:
                self._total_reward -= self[oid].reward or 0.0
                del self[oid]
        if orphan_ids:
            logger.info(
                "Session %s: dropped %d retry-orphan completion(s): %s",
                self._session_id,
                len(orphan_ids),
                sorted(orphan_ids),
            )
        return list(orphan_ids)

    def apply_reward_discount(
        self, turn_discount: float = 1.0
    ) -> dict[str, InteractionWithTokenLogpReward]:
        """Apply backward discounted rewards across cached completions/responses.

        This method iterates over the cached completions/responses in reverse creation
        (insertion) order and applies a geometric discount to propagate reward
        signal backward in time. The most recent completion/response is treated as the
        starting point. If it does not have an explicit reward, a warning is
        logged and a default reward of ``0.0`` is used. For each earlier
        completion/response, its reward is initialized to ``0.0`` if unset, then the
        discounted reward from the next later completion/response is added:

        ``reward[i] += reward[i+1] * turn_discount``.

        Typically called before exporting completions/responses in 'individual' style
        to each completion/response is assigned with a valid reward value.

        Parameters
        ----------
        turn_discount : float, optional
            The per-turn discount factor applied when propagating reward
            backward from a later completion/response to an earlier one, by default 1.0.

        Returns
        -------
        Dict[str, InteractionWithTokenLogpReward]
            A shallow copy of the completion/response cache after rewards have been
            updated in-place.
        """
        # Assign rewards to interactions in cache based on their creation order
        if self._apply_reward_discount_called:
            raise RuntimeError("apply_reward_discount should only be called once.")
        self._apply_reward_discount_called = True
        reversed_interactions = list(reversed(self.values()))

        if reversed_interactions:
            current_reward = 0.0
            for i, interaction in enumerate(reversed_interactions):
                if interaction.reward is None:
                    # If the last-created interaction has no reward set, log a warning
                    if i == 0:
                        logger.warning(
                            "The most recent interaction does not have a reward set. "
                            "All interactions will have None reward."
                        )
                    interaction.reward = 0.0

                current_reward = current_reward * turn_discount + interaction.reward
                interaction.reward = current_reward
                if interaction._cache is not None:
                    # Discount changes returns, not the recorded task score.
                    interaction._cache = {
                        **interaction._cache,
                        "rewards": _filled_reward_tensor(
                            interaction._cache, "rewards", current_reward
                        ),
                    }
        return dict(**self)

    def __setitem__(
        self,
        key: str,
        value: InteractionWithTokenLogpReward,
    ) -> None:
        """Add a new interaction to the cache, automatically building parent-child relationships."""
        if value.messages is None:
            raise ValueError(
                "Interaction messages must be set to find parent relationship."
            )

        def _is_similar_on_last_message(
            a: list[dict], b: list[dict]
        ) -> tuple[bool, dict[str, Any] | None, dict[str, Any] | None]:
            if len(a) > len(b):
                return False, None, None
            last_a_message = a[-1]
            last_b_message = b[len(a) - 1]

            same_keys = set(last_a_message.keys()).intersection(
                set(last_b_message.keys())
            )
            for key in same_keys:
                if last_a_message[key] != last_b_message[key]:
                    return False, None, None
            diff_a_message = {
                k: v for k, v in last_a_message.items() if k not in same_keys
            }
            diff_b_message = {
                k: v for k, v in last_b_message.items() if k not in same_keys
            }
            return True, diff_a_message, diff_b_message

        # Construct parent-child relationships using longest prefix rule.
        interactions = sorted(
            self.values(), key=lambda x: len(x.messages), reverse=True
        )
        child_msgs = value.messages

        for parent in interactions:
            # Skip interactions that are still being processed (output_message_list not set yet)
            # This can happen with concurrent requests where a streaming request hasn't
            # finished setting up yet. Such interactions cannot be parents anyway.
            if parent.output_message_list is None or parent.messages is None:
                continue
            parent_data = parent.messages + parent.output_message_list
            if self._prefix_matcher(parent_data, child_msgs):
                value.parent = parent
                break
            elif self._prefix_matcher(parent.messages, child_msgs):
                self._match_fail_count += 1

                logger.warning(
                    "Prefix mismatch (occurrence %d, session=%s): "
                    "parent.messages (len=%d) is a prefix of child (len=%d), "
                    "but parent_data (messages+output, len=%d) is not.",
                    self._match_fail_count,
                    self._session_id,
                    len(parent.messages),
                    len(child_msgs),
                    len(parent_data),
                )
                self._dump_mismatch(
                    parent_data=parent_data,
                    child_msgs=child_msgs,
                    parent_id=parent.interaction_id,
                    child_key=key,
                )

                is_similar, diff_a, diff_b = _is_similar_on_last_message(
                    parent_data, child_msgs
                )
                if is_similar:
                    logger.warning(
                        "Found a parent interaction with similar last message content, "
                        "but not a strict prefix match (occurrence %d, "
                        "session=%s, parent_len=%d, child_len=%d). "
                        "If you wish to use concat mode and build a conversation tree:\n"
                        "1. For completion, append `chat_completion.choices[0].message.model_dump()` to your messages.\n"
                        "2. For response, extend `[o.model_dump() for o in response.output]` to your messages.\n"
                        "Different keys in parent last message: %s\n"
                        "Different keys in child last message: %s",
                        self._match_fail_count,
                        self._session_id,
                        len(parent_data),
                        len(child_msgs),
                        diff_a,
                        diff_b,
                    )
        with self._lock:
            super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        # Failed model requests remove their placeholders concurrently with
        # scalar reward assignment.
        with self._lock:
            super().__delitem__(key)

    def _dump_mismatch(
        self,
        parent_data: list[dict],
        child_msgs: list[dict],
        parent_id: str | None,
        child_key: str,
    ) -> None:
        """Dump mismatched parent/child messages to a JSON file for debugging."""
        dump_dir_env = os.environ.get(_MISMATCH_DUMP_DIR_ENV)
        if not dump_dir_env:
            return
        try:
            dump_limit = int(
                os.environ.get(
                    _MISMATCH_DUMP_LIMIT_ENV, str(_DEFAULT_MISMATCH_DUMP_LIMIT)
                )
            )
            if dump_limit > 0 and self._match_fail_count > dump_limit:
                return

            dump_dir = Path(dump_dir_env)
            dump_dir.mkdir(parents=True, exist_ok=True)

            ts = time.strftime("%Y%m%d_%H%M%S")
            filename = f"mismatch_{self._session_id}_{self._match_fail_count}_{ts}.json"
            dump_path = dump_dir / filename

            first_diff_idx = None
            for i, (pm, cm) in enumerate(zip(parent_data, child_msgs)):
                if pm != cm:
                    first_diff_idx = i
                    break

            dump = {
                "session_id": self._session_id,
                "occurrence": self._match_fail_count,
                "parent_id": parent_id,
                "child_key": child_key,
                "parent_len": len(parent_data),
                "child_len": len(child_msgs),
                "first_diff_idx": first_diff_idx,
                "parent_data": parent_data,
                "child_msgs": child_msgs,
            }

            with open(dump_path, "w", encoding="utf-8") as f:
                json.dump(dump, f, indent=2, ensure_ascii=False, default=str)

            logger.info("Mismatch dump saved to %s", dump_path)
        except Exception as e:
            logger.warning("Failed to dump mismatch: %s", e)

    def export_interactions(
        self,
        style: str,
        reward_discount: float | None = None,
        drop_retry_orphans: bool = False,
    ) -> dict[str, InteractionWithTokenLogpReward]:
        """Export cached completions/responses in different formats.

        When ``style='concat'``, this method constructs a conversation tree by
        linking completions/responses whose input message lists form a strict-prefix
        relationship. The longest-prefix rule is used to determine each node's
        parent. It then returns only leaf-node completions/responses (those without
        children). No reward propagation is performed here.

        When ``style='individual'``, all cached completions/responses are returned as-is
        without constructing the tree. Training callers should use the rollout
        finalizer to apply response-validation policy before reward discounting.

        Parameters
        ----------
        style : str, optional
            The export style, either ``'concat'`` (build tree and return leaves)
            or ``'individual'`` (return all), by default 'concat'.
        reward_discount : float, optional
            Backward reward discount for ``'individual'`` export. It is not
            applied to concat leaves because a global insertion order can cross
            branch boundaries.
        drop_retry_orphans : bool, optional
            Remove unconsumed retry siblings before exporting.

        Returns
        -------
        Dict[str, InteractionWithTokenLogpReward]
            A mapping from completion/response ID to completion/response objects. For
            ``'concat'``, this contains only leaf nodes. For ``'individual'``,
            this contains all cached completions/responses.

        Raises
        ------
        ValueError
            If an unsupported ``style`` is provided.
        """
        if style not in {"concat", "individual"}:
            raise ExportValidationError(f"Invalid export interactions style {style}")
        if drop_retry_orphans:
            self.drop_retry_orphans()
        if (
            style == "individual"
            and reward_discount is not None
            and not self._apply_reward_discount_called
        ):
            self.apply_reward_discount(turn_discount=reward_discount)

        cache = self
        if len(cache) == 0:
            return {}

        # Filter out incomplete interactions (those still being processed)
        # This can happen when using anthropic agent sdk
        # where Claude Code CLI may send internal requests (e.g., git history analysis)
        # that are still in-flight when the main user request completes.
        complete_cache = {}
        for id, interaction in self.items():
            if (
                interaction.interaction_id is None
                or interaction.output_message_list is None
            ):
                logger.warning(
                    f"Skipping incomplete interaction during export: cache_key={id}, "
                    f"messages={interaction.messages[:1] if interaction.messages else []}..."
                )
                continue
            if interaction.interaction_id != id:
                raise ValueError(
                    f"Interaction ID mismatch: {interaction.interaction_id} != {id}"
                )
            complete_cache[id] = interaction

        if len(complete_cache) == 0:
            return {}

        if style == "concat":
            for interaction in complete_cache.values():
                if interaction.chat_template_type != "concat":
                    raise ExportValidationError(
                        "Cannot export interactions in 'concat' style when "
                        "interaction.chat_template_type != 'concat' for any interaction. "
                        "This is because when applying chat template using some "
                        "tokenizers, there might be some tokens added or removed "
                        "(e.g. think tokens), making it impossible to construct the conversation tree. "
                        "Please use 'individual' style instead."
                    )

            # Build children mapping to find leaf nodes.
            has_children = set()
            for obj in complete_cache.values():
                if obj.parent is not None:
                    has_children.add(obj.parent.interaction_id)

            # Return only leaf nodes (nodes without children)
            return {
                id: interaction
                for id, interaction in complete_cache.items()
                if id not in has_children
            }

        elif style == "individual":
            return dict(**complete_cache)
