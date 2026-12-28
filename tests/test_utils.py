import pytest
import torch

import areal.utils.data as data_module
from areal.api.cli_args import MicroBatchSpec
from areal.engine.core.train_engine import (
    compute_microbatch_loss_weight,
    reorder_and_pad_outputs,
)
from areal.trainer.dpo.dpo_engine import _dpo_loss_weight
from areal.trainer.rw.rw_engine import _rw_loss_weight
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    MicroBatchList,
    align_mb_list_sequences,
    pack_tensor_dict,
    pad_and_stack_tensors_along_first_dim,
    pad_mb_list,
    pad_sequences_to_tensors,
    reorder_list,
    split_padded_tensor_dict_into_mb_list,
    split_training_batch_into_microbatches,
    unpack_sequence,
    unpad_logits,
)

BS = 16
MAX_ANSWER_LEN = 16
MAX_PROMPT_LEN = 8
VOCAB_SIZE = 100


@pytest.mark.parametrize(
    ("seq_lens", "seq_align_to", "expected_cu_seqlens"),
    [
        ([14010], 1, [0, 14010]),
        ([7, 130], 8, [0, 8, 144]),
    ],
)
def test_align_mb_list_sequences_does_not_add_batch_row(
    seq_lens, seq_align_to, expected_cu_seqlens
):
    """BSHD sequence alignment must preserve the number of real batch rows."""
    total_length = sum(seq_lens)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    input_ids = torch.arange(total_length)
    mb = {
        "input_ids": input_ids,
        "position_ids": torch.cat([torch.arange(length) for length in seq_lens]),
        "cu_seqlens": cu_seqlens,
        "max_seqlen": max(seq_lens),
    }
    mb_list = MicroBatchList(
        data=mb,
        mb_spec=MicroBatchSpec(),
        mbs=[mb],
        group_lens=[total_length],
    )

    aligned = align_mb_list_sequences(mb_list, seq_align_to=seq_align_to)

    assert aligned.padded_mbs is not None
    assert aligned.old_cu_seqlens_list is not None
    padded_mb = aligned.padded_mbs[0]
    assert padded_mb["cu_seqlens"].tolist() == expected_cu_seqlens
    assert padded_mb["cu_seqlens"].numel() == len(seq_lens) + 1
    assert aligned.padding_lengths == [0]
    assert aligned.padded_to_lengths == [expected_cu_seqlens[-1]]
    assert torch.all(
        (padded_mb["cu_seqlens"][1:] - padded_mb["cu_seqlens"][:-1]) % seq_align_to == 0
    ).item()

    restored_ids = unpad_logits(
        padded_mb["input_ids"],
        padding_length=0,
        cu_seqlens=padded_mb["cu_seqlens"],
        old_cu_seqlens=aligned.old_cu_seqlens_list[0],
    )
    torch.testing.assert_close(restored_ids, input_ids, rtol=0, atol=0)


@pytest.fixture
def mock_padded_data():
    prompt_lens = torch.randint(1, MAX_PROMPT_LEN, size=(BS,))
    answer_lens = torch.randint(1, MAX_ANSWER_LEN, size=(BS,))
    all_data = []
    for prompt_len, ans_len in zip(prompt_lens, answer_lens):
        prompt_len = int(prompt_len)
        ans_len = int(ans_len)
        seq = dict(
            input_ids=torch.randint(0, VOCAB_SIZE, size=(prompt_len + ans_len,)),
            loss_mask=torch.tensor([0] * prompt_len + [1] * ans_len),
            logprobs=torch.randn(prompt_len + ans_len),
            position_ids=torch.arange(prompt_len + ans_len),
        )
        all_data.append(seq)
    return pad_sequences_to_tensors(all_data)


@pytest.mark.parametrize("max_tokens_per_mb", [24, 36, 48, 100])
@pytest.mark.parametrize("n_mbs", [1, 2, 4, 8])
@pytest.mark.parametrize("n_mbs_divisor", [1, 2, 3])
def test_micro_batch_split(mock_padded_data, n_mbs, max_tokens_per_mb, n_mbs_divisor):
    mb_spec = MicroBatchSpec(
        n_mbs=n_mbs, max_tokens_per_mb=max_tokens_per_mb, n_mbs_divisor=n_mbs_divisor
    )

    # Unpad and split to microbatches
    packed_data = pack_tensor_dict(mock_padded_data)
    original_lens = packed_data["cu_seqlens"][1:] - packed_data["cu_seqlens"][:-1]
    assert torch.allclose(
        original_lens.long(), mock_padded_data["attention_mask"].sum(1)
    )
    split_result = split_padded_tensor_dict_into_mb_list(mock_padded_data, mb_spec)
    split_result.mbs = [pack_tensor_dict(mb) for mb in split_result.mbs]
    reordered_lens = [original_lens[i] for i in split_result.forward_indices]

    # assert microbatch split result does not violate requirements
    assert len(split_result.mbs) >= n_mbs
    assert len(split_result.mbs) % n_mbs_divisor == 0

    # test reorder back
    for key in split_result.mbs[0].keys():
        if key in ["cu_seqlens", "max_seqlen"]:
            continue

        # assert microbatch split result does not violate requirements
        for mb in split_result.mbs:
            assert mb[key].shape[0] <= max_tokens_per_mb

        x = torch.cat([mb[key] for mb in split_result.mbs])
        xs = unpack_sequence(x, lens=reordered_lens)
        xs = reorder_list(xs, split_result.backward_indices)
        x = torch.cat(xs)
        assert torch.allclose(x, packed_data[key])
        y = pad_and_stack_tensors_along_first_dim(xs)
        assert torch.allclose(mock_padded_data[key], y)


@pytest.mark.parametrize("granularity", [1, 2])
@pytest.mark.parametrize("n_mbs,divisor", [(1, 1), (4, 2)])
def test_micro_batch_split_padded_input_respects_forward_budget(
    granularity, n_mbs, divisor
):
    """Long and short sequences cannot hide rectangular padding from the budget."""
    lengths = [207, 207, 41, 39, 37, 35, 33, 31]
    data = pad_sequences_to_tensors(
        [
            {"input_ids": torch.full((length,), i, dtype=torch.int64)}
            for i, length in enumerate(lengths)
        ]
    )
    spec = MicroBatchSpec(
        n_mbs=n_mbs,
        n_mbs_divisor=divisor,
        granularity=granularity,
        max_tokens_per_mb=512,
    )

    mb_list = split_padded_tensor_dict_into_mb_list(
        data, spec, seq_align_to=16, padded=True
    )

    assert len(mb_list.mbs) >= n_mbs
    assert len(mb_list.mbs) % divisor == 0
    assert sorted(mb_list.forward_indices) == list(range(len(lengths)))
    seen = []
    for mb in mb_list.mbs:
        aligned_max = ((int(mb["attention_mask"].sum(1).max()) + 15) // 16) * 16
        assert mb["input_ids"].shape[0] * aligned_max <= 512
        assert mb["input_ids"].shape[0] % granularity == 0
        seen.extend(mb["input_ids"][:, 0].tolist())
    assert [seen[i] for i in mb_list.backward_indices] == list(range(len(lengths)))


def test_micro_batch_split_accounts_for_sequence_alignment():
    sequences = [
        {
            "input_ids": torch.arange(length),
            "position_ids": torch.arange(length),
        }
        for length in (255, 255, 2)
    ]
    padded_data = pad_sequences_to_tensors(sequences)
    mb_spec = MicroBatchSpec(n_mbs=1, max_tokens_per_mb=512)

    mb_list = split_padded_tensor_dict_into_mb_list(
        padded_data, mb_spec, seq_align_to=16
    )
    mb_list.mbs = [pack_tensor_dict(mb) for mb in mb_list.mbs]
    mb_list = pad_mb_list(mb_list, seq_align_to=16)

    assert len(mb_list.mbs) == 2
    for padded_mb, padded_to_length in zip(
        mb_list.padded_mbs, mb_list.padded_to_lengths
    ):
        actual_tokens = int(padded_mb["cu_seqlens"][-1].item())
        assert actual_tokens == padded_to_length
        assert actual_tokens <= mb_spec.max_tokens_per_mb


def test_pack_tensor_dict_keeps_valid_prefix_of_each_row():
    seq_len = 7
    lens = torch.tensor([5, 0, 3, 7])
    attention_mask = torch.arange(seq_len) < lens[:, None]
    rewards = torch.randn(4)
    data = {
        "input_ids": torch.randint(0, VOCAB_SIZE, (4, seq_len), dtype=torch.int32),
        "attention_mask": attention_mask,
        "loss_mask": torch.rand(4, seq_len) > 0.5,
        "logprobs": torch.randn(4, seq_len),
        # Same stride-0 layout as amend_position_ids.
        "position_ids": torch.arange(seq_len).expand(4, -1),
        "sampler_head_logprobs": torch.randn(4, seq_len, 3),
        "rewards": rewards,
        "flag": True,
    }

    packed = pack_tensor_dict(data)

    assert "attention_mask" not in packed
    assert packed["cu_seqlens"].dtype == torch.int32
    assert packed["cu_seqlens"].tolist() == [0, 5, 5, 8, 15]
    assert packed["max_seqlen"] == 7
    for key in (
        "input_ids",
        "loss_mask",
        "logprobs",
        "position_ids",
        "sampler_head_logprobs",
    ):
        assert packed[key].is_contiguous()
        torch.testing.assert_close(
            packed[key], data[key][attention_mask], rtol=0.0, atol=0.0
        )
    assert packed["rewards"] is rewards
    assert packed["flag"] is True


def test_pack_tensor_dict_host_reads_do_not_scale_with_rows(monkeypatch):
    batch_size, seq_len = 32, 16
    lens = torch.randint(1, seq_len + 1, (batch_size,))
    data = {
        "input_ids": torch.randint(0, VOCAB_SIZE, (batch_size, seq_len)),
        "attention_mask": torch.arange(seq_len) < lens[:, None],
        "logprobs": torch.randn(batch_size, seq_len),
        "loss_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
    }
    host_reads = []
    item, tolist = torch.Tensor.item, torch.Tensor.tolist
    monkeypatch.setattr(
        torch.Tensor, "item", lambda t: host_reads.append("item") or item(t)
    )
    monkeypatch.setattr(
        torch.Tensor, "tolist", lambda t: host_reads.append("tolist") or tolist(t)
    )

    packed = pack_tensor_dict(data)
    monkeypatch.undo()

    # Each host read synchronizes with the device when the batch is on an accelerator.
    assert len(host_reads) <= 2
    assert packed["cu_seqlens"][-1].item() == lens.sum().item()


def _preference_batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.arange(6).view(2, 3),
        "attention_mask": torch.ones(2, 3, dtype=torch.bool),
    }


@pytest.mark.parametrize("loss_weight_fn", [_dpo_loss_weight, _rw_loss_weight])
def test_transport_padding_bypasses_objective_weight(loss_weight_fn):
    mb_list = split_padded_tensor_dict_into_mb_list(
        _preference_batch(),
        MicroBatchSpec(n_mbs=2, granularity=2),
        allow_transport_padding=True,
    )
    mb_list.mbs = [pack_tensor_dict(mb) for mb in mb_list.mbs]
    semantic_mb, transport_mb = sorted(
        mb_list.mbs, key=lambda mb: TRANSPORT_DUMMY_KEY in mb
    )

    # A model-valid preference pair has non-zero objective weight. The transport
    # marker, rather than objective-specific fields, is what makes it weightless.
    torch.testing.assert_close(
        loss_weight_fn(transport_mb), torch.tensor(1.0), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        compute_microbatch_loss_weight(semantic_mb, loss_weight_fn),
        torch.tensor(1.0),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        compute_microbatch_loss_weight(transport_mb, loss_weight_fn),
        torch.tensor(0.0),
        rtol=0.0,
        atol=0.0,
    )

    pad_mb_list(mb_list)
    assert all(
        TRANSPORT_DUMMY_KEY not in padded_mb for padded_mb in mb_list.padded_mbs or []
    )


@pytest.mark.parametrize("sequence_alignment", [False, True])
def test_noop_packed_padding_preserves_semantic_transport_marker(sequence_alignment):
    transport_mb = pack_tensor_dict(
        {
            "input_ids": torch.zeros(1, 1, dtype=torch.long),
            "attention_mask": torch.ones(1, 1, dtype=torch.bool),
            TRANSPORT_DUMMY_KEY: True,
        }
    )
    mb_list = MicroBatchList(
        data=transport_mb,
        mb_spec=MicroBatchSpec(max_tokens_per_mb=1),
        mbs=[transport_mb],
        group_lens=[1],
        transport_dummy_count=1,
    )

    if sequence_alignment:
        align_mb_list_sequences(mb_list)
    else:
        pad_mb_list(mb_list, pad_to_maximum=True)

    assert mb_list.padding_lengths == [0]
    assert mb_list.mbs[0][TRANSPORT_DUMMY_KEY] is True
    assert mb_list.padded_mbs is not None
    assert TRANSPORT_DUMMY_KEY not in mb_list.padded_mbs[0]

    def _loss_weight(_microbatch):
        pytest.fail("transport dummy reached the objective weight callback")

    torch.testing.assert_close(
        compute_microbatch_loss_weight(mb_list.mbs[0], _loss_weight),
        torch.tensor(0.0),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("sync_mbs", [False, True])
def test_forward_transport_padding_is_removed_from_outputs(padded, sync_mbs):
    data = {
        "input_ids": torch.arange(3).view(1, 3),
        "attention_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    mb_list = split_padded_tensor_dict_into_mb_list(
        data,
        MicroBatchSpec(n_mbs=3, max_tokens_per_mb=16),
        allow_transport_padding=True,
        seq_align_to=16,
        padded=padded,
        sync_mbs=sync_mbs,
    )
    outputs = [mb["input_ids"][mb["attention_mask"]].float() for mb in mb_list.mbs]

    result = reorder_and_pad_outputs(outputs, [3], mb_list)

    torch.testing.assert_close(
        result, torch.tensor([[0.0, 1.0, 2.0]]), rtol=0.0, atol=0.0
    )


def test_transport_padding_converges_to_distributed_microbatch_count(monkeypatch):
    monkeypatch.setattr(data_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(data_module.dist, "get_world_size", lambda _group=None: 2)

    def _all_gather_counts(output, local_count, group=None):
        del group
        output[:] = [3, local_count]

    monkeypatch.setattr(data_module.dist, "all_gather_object", _all_gather_counts)

    mb_list = split_padded_tensor_dict_into_mb_list(
        {
            "input_ids": torch.arange(3).view(1, 3),
            "attention_mask": torch.ones(1, 3, dtype=torch.bool),
        },
        MicroBatchSpec(),
        allow_transport_padding=True,
    )

    assert len(mb_list.mbs) == 3
    assert mb_list.transport_dummy_count == 2
    assert sum(TRANSPORT_DUMMY_KEY in mb for mb in mb_list.mbs) == 2


def _training_batch(batch_size: int) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.arange(batch_size * 3).view(batch_size, 3),
        "attention_mask": torch.ones(batch_size, 3, dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1, 1]], dtype=torch.bool).repeat(batch_size, 1),
        "advantages": torch.ones(batch_size, 3),
    }


@pytest.mark.parametrize(
    ("rank", "batch_size", "expected_semantic_steps"),
    [(0, 1, [True, False, False]), (1, 2, [False, True, True])],
)
def test_synchronized_training_schedule_has_semantic_global_member_per_step(
    monkeypatch, rank, batch_size, expected_semantic_steps
):
    monkeypatch.setattr(data_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(data_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(data_module.dist, "get_rank", lambda group=None: rank)

    def _all_gather_counts(output, value, group=None):
        del value, group
        output[:] = [1, 2]

    monkeypatch.setattr(data_module.dist, "all_gather_object", _all_gather_counts)

    schedule = split_training_batch_into_microbatches(
        _training_batch(batch_size),
        n_mbs=4,
    )

    assert len(schedule) == 3
    assert [
        TRANSPORT_DUMMY_KEY not in microbatch for microbatch in schedule
    ] == expected_semantic_steps
    assert all(
        bool(microbatch["loss_mask"].any()) == is_semantic
        for microbatch, is_semantic in zip(
            schedule, expected_semantic_steps, strict=True
        )
    )


@pytest.mark.parametrize(
    ("rank", "batch_size", "expected_semantic_steps"),
    [(0, 3, [True, True, True]), (1, 1, [True, False, False])],
)
def test_synchronized_training_schedule_preserves_extra_local_microbatches(
    monkeypatch, rank, batch_size, expected_semantic_steps
):
    monkeypatch.setattr(data_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(data_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(data_module.dist, "get_rank", lambda group=None: rank)

    def _all_gather_counts(output, value, group=None):
        del value, group
        output[:] = [3, 1]

    def _split_into_local_microbatches(data, mb_spec, sync_mbs):
        assert sync_mbs is False
        microbatches = [
            {key: value[index : index + 1] for key, value in data.items()}
            for index in range(batch_size)
        ]
        return MicroBatchList(
            data=data,
            mb_spec=mb_spec,
            mbs=microbatches,
            group_lens=[1] * batch_size,
        )

    monkeypatch.setattr(data_module.dist, "all_gather_object", _all_gather_counts)
    monkeypatch.setattr(
        data_module,
        "split_padded_tensor_dict_into_mb_list",
        _split_into_local_microbatches,
    )

    schedule = split_training_batch_into_microbatches(
        _training_batch(batch_size),
        n_mbs=2,
    )

    assert len(schedule) == 3
    assert [
        TRANSPORT_DUMMY_KEY not in microbatch for microbatch in schedule
    ] == expected_semantic_steps


def test_tensor_container_skeleton_round_trip():
    item = {
        "input_ids": torch.arange(6, dtype=torch.long).view(2, 3),
        "nested": [torch.ones(2, dtype=torch.bool), {"logprobs": torch.randn(4)}],
        "reward": 1.5,
        "task": "math",
    }

    tensors: list[torch.Tensor] = []
    skeleton = data_module._deconstruct_tensor_container(item, tensors)
    rebuilt = data_module._reconstruct_tensor_container(skeleton, iter(tensors))

    assert torch.equal(rebuilt["input_ids"], item["input_ids"])
    assert torch.equal(rebuilt["nested"][0], item["nested"][0])
    assert torch.equal(rebuilt["nested"][1]["logprobs"], item["nested"][1]["logprobs"])
    assert rebuilt["reward"] == 1.5
    assert rebuilt["task"] == "math"


def test_skeleton_tensor_leaves_follow_depth_first_order():
    tensors: list[torch.Tensor] = []
    items = [
        {"a": torch.zeros(1, dtype=torch.long), "b": [torch.zeros(2)]},
        {"a": torch.zeros(3, dtype=torch.long)},
    ]
    skeletons = [
        data_module._deconstruct_tensor_container(item, tensors) for item in items
    ]

    leaves = data_module._skeleton_tensor_leaves(skeletons)

    assert [leaf.shape for leaf in leaves] == [(1,), (2,), (3,)]
    assert [leaf.dtype for leaf in leaves] == [torch.long, torch.float32, torch.long]
    assert [leaf.numel for leaf in leaves] == [1, 2, 3]


@pytest.mark.parametrize(
    ("batch_align_to", "fixed", "expected"),
    [(682, False, 4774), (818, False, 4908), (292, False, 4380), (818, True, 8192)],
)
def test_archon_dynamic_page_padding(batch_align_to, fixed, expected):
    # Archon supplies its own BF16 page alignment for hidden sizes 1536, 2560, 3584.
    row = dict(
        cu_seqlens=torch.tensor([0, 4096], dtype=torch.int32),
        max_seqlen=4096,
        input_ids=torch.arange(4096),
    )
    batches = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(max_tokens_per_mb=8192),
        mbs=[row],
        group_lens=[4096],
    )
    result = pad_mb_list(batches, batch_align_to=batch_align_to, pad_to_maximum=fixed)
    assert result.padded_to_lengths == [expected]
    assert result.padded_mbs[0]["input_ids"].numel() == expected
    assert result.padded_mbs[0]["cu_seqlens"].tolist() == [0, 4096, expected]


@pytest.mark.parametrize(
    ("seq", "pack"), [(None, 256), (32, 0), (32, -32), (32, 48), (0, 256)]
)
def test_invalid_pack_alignment(seq, pack):
    row = dict(cu_seqlens=torch.tensor([0, 32]), max_seqlen=32)
    with pytest.raises(ValueError, match="pack_align_to"):
        data_module.pad_packed_tensor_dict(
            row, None, seq_align_to=seq, pack_align_to=pack
        )


def test_pack_alignment_with_fixed_target():
    row = dict(cu_seqlens=torch.tensor([0, 512]), max_seqlen=512)
    mb, *_ = data_module.pad_packed_tensor_dict(
        row, 768, seq_align_to=32, pack_align_to=512
    )
    assert mb["cu_seqlens"].tolist() == [0, 512, 1024]


@pytest.mark.parametrize(
    ("lengths", "alignment", "pack", "max_len"),
    [([64] * 33, 32, 2048, 128), ([208, 208, 15008], 16, 1024, 15008)],
)
def test_pack_alignment_fills_short_rows(lengths, alignment, pack, max_len):
    row = dict(
        cu_seqlens=torch.tensor([0, *lengths]).cumsum(0), max_seqlen=max(lengths)
    )
    mb, *_ = data_module.pad_packed_tensor_dict(
        row, None, seq_align_to=alignment, pack_align_to=pack
    )
    assert mb["max_seqlen"] == max_len
    assert mb["cu_seqlens"][-1] == ((sum(lengths) + pack - 1) // pack) * pack
    assert (mb["cu_seqlens"].diff() >= torch.tensor(lengths)).all()
