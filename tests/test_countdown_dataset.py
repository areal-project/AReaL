import random

import pytest

from examples.countdown import countdown
from examples.countdown.countdown import CountDown, puzzle_key


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[-1]["content"]


@pytest.fixture(autouse=True)
def fake_tokenizer(monkeypatch):
    monkeypatch.setattr(
        countdown.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _FakeTokenizer(),
    )


def _keys(rows):
    return {puzzle_key(row["target"], row["numbers"]) for row in rows}


def test_puzzle_key_ignores_operand_order():
    assert puzzle_key(12, [3, 1, 2]) == puzzle_key(12, [1, 2, 3])
    assert puzzle_key(12, [1, 2, 3]) != puzzle_key(13, [1, 2, 3])


def test_splits_share_no_puzzle():
    train, valid, test = countdown.create_countdown_datasets(
        seed=42, num_samples=3000, eval_size=150
    )

    assert (len(train), len(valid), len(test)) == (3000, 150, 150)
    assert _keys(valid).isdisjoint(_keys(test))
    assert _keys(train).isdisjoint(_keys(valid))
    assert _keys(train).isdisjoint(_keys(test))


def test_evaluation_puzzles_are_unique_within_each_split():
    _, valid, test = countdown.create_countdown_datasets(
        seed=7, num_samples=10, eval_size=150
    )

    assert len(_keys(valid)) == len(valid)
    assert len(_keys(test)) == len(test)


def test_get_task_skips_excluded_puzzles():
    random.seed(0)
    game = CountDown(max_target=12, min_target=12)
    first = game.get_task(apply_chat_template=True)
    excluded = {puzzle_key(first["target"], first["numbers"])}

    for _ in range(100):
        task = game.get_task(apply_chat_template=True, exclude=excluded)
        assert puzzle_key(task["target"], task["numbers"]) not in excluded
        excluded.add(puzzle_key(task["target"], task["numbers"]))


def test_get_task_without_exclude_still_repeats_puzzles():
    random.seed(0)
    game = CountDown(max_target=12, min_target=12, start_probs=[1.0, 0.0, 0.0])
    keys = [
        puzzle_key(task["target"], task["numbers"])
        for task in (game.get_task(apply_chat_template=True) for _ in range(400))
    ]

    assert len(set(keys)) < len(keys)
