# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pytest

pytest.importorskip("ray")

from verl.trainer.ppo.ray_trainer import compute_spec_decode_metrics, extract_spec_decode_stats


class _FakeLinkedList:
    """Iterable without list inheritance or ``tolist``, like TQ columns."""

    def __init__(self, values):
        self._values = values

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)


class _ToListContainer:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


def _spec_fields(drafts=3, accepts=2, verifies=1):
    return {
        "spec_num_draft_tokens": drafts,
        "spec_num_accepted_tokens": accepts,
        "spec_num_verify_steps": verifies,
    }


@pytest.mark.parametrize(
    "container",
    [
        [_spec_fields(), _spec_fields(drafts=4, accepts=1)],
        _FakeLinkedList([_spec_fields(), _spec_fields(drafts=4, accepts=1)]),
        _ToListContainer([_spec_fields(), _spec_fields(drafts=4, accepts=1)]),
    ],
)
def test_extract_spec_decode_stats_accepts_supported_list_like_containers(container):
    drafts, accepts, verifies = extract_spec_decode_stats(container)

    assert drafts == [3, 4]
    assert accepts == [2, 1]
    assert verifies == [1, 1]


def test_extract_spec_decode_stats_accepts_numpy_integral_scalars():
    stats = extract_spec_decode_stats([_spec_fields(drafts=np.int64(4), accepts=np.int32(3), verifies=np.int16(2))])

    assert stats == ([4], [3], [2])
    assert all(type(value) is int for column in stats for value in column)


@pytest.mark.parametrize(
    "extra_fields",
    [
        None,
        [{}],
        [{"spec_num_draft_tokens": 3, "spec_num_accepted_tokens": 2}],
        [_spec_fields(accepts=None)],
        [_spec_fields(), {}],
        [_spec_fields(drafts=True)],
        [_spec_fields(accepts=False)],
        [_spec_fields(verifies=-1)],
        [_spec_fields(drafts=-1)],
        [_spec_fields(drafts=1, accepts=2)],
    ],
)
def test_extract_spec_decode_stats_skips_unavailable_partial_or_invalid_real_metrics(extra_fields):
    stats = extract_spec_decode_stats(extra_fields)

    assert stats == (None, None, None)
    assert compute_spec_decode_metrics(*stats) == {}


def test_extract_spec_decode_stats_requires_mask_alignment():
    with pytest.raises(ValueError, match="same length"):
        extract_spec_decode_stats([_spec_fields(), _spec_fields()], non_padding_mask=np.array([True]))


@pytest.mark.parametrize("mask", [[1], [[True]], ["yes"]])
def test_extract_spec_decode_stats_requires_boolean_mask(mask):
    with pytest.raises(ValueError, match="boolean"):
        extract_spec_decode_stats([_spec_fields()], non_padding_mask=mask)


def test_extract_spec_decode_stats_uses_safe_placeholders_for_padding():
    stats = extract_spec_decode_stats(
        [{"malformed": "padding is ignored"}, _spec_fields(drafts=3, accepts=3)],
        non_padding_mask=np.array([False, True]),
    )

    assert stats == ([0, 3], [0, 3], [0, 1])
    metrics = compute_spec_decode_metrics(*stats, non_padding_mask=np.array([False, True]))
    assert metrics["rollout/spec_accept_rate"] == 1.0
    assert metrics["rollout/spec_accept_length"] == 4.0


def test_extract_spec_decode_stats_all_padding_produces_no_metrics():
    mask = np.array([False, False])
    stats = extract_spec_decode_stats([None, {}], non_padding_mask=mask)

    assert stats == ([0, 0], [0, 0], [0, 0])
    assert compute_spec_decode_metrics(*stats, non_padding_mask=mask) == {}


def test_spec_decode_metrics_detect_drafts_with_zero_acceptance():
    metrics = compute_spec_decode_metrics(
        spec_drafts=np.array([3, 3, 3]),
        spec_accepts=np.array([0, 0, 0]),
        spec_verifies=np.array([1, 1, 1]),
    )

    assert metrics["rollout/spec_accept_rate"] == 0.0
    assert metrics["rollout/spec_accept_length"] == 1.0


def test_spec_decode_metrics_report_nonzero_acceptance_after_recovery():
    metrics = compute_spec_decode_metrics(
        spec_drafts=np.array([3, 3, 3]),
        spec_accepts=np.array([3, 2, 1]),
        spec_verifies=np.array([1, 1, 1]),
    )

    assert metrics["rollout/spec_accept_rate"] > 0.0
    assert metrics["rollout/spec_accept_length"] > 1.0


def test_spec_decode_metrics_drop_padded_placeholders():
    metrics = compute_spec_decode_metrics(
        spec_drafts=np.array([3, 3, 3]),
        spec_accepts=np.array([3, 0, 0]),
        spec_verifies=np.array([1, 1, 1]),
        non_padding_mask=np.array([True, False, False]),
    )

    assert metrics["rollout/spec_accept_rate"] == 1.0
    assert metrics["rollout/spec_accept_length"] == 4.0


@pytest.mark.parametrize(
    ("drafts", "accepts", "verifies"),
    [
        ([True], [0], [1]),
        ([1], [False], [1]),
        ([1], [0], [-1]),
        ([-1], [0], [1]),
    ],
)
def test_spec_decode_metrics_reject_invalid_direct_counter_inputs(drafts, accepts, verifies):
    with pytest.raises(ValueError, match="non-negative integer counters"):
        compute_spec_decode_metrics(drafts, accepts, verifies)


def test_spec_decode_metrics_rejects_partial_columns_and_length_mismatch():
    with pytest.raises(ValueError, match="require all three"):
        compute_spec_decode_metrics([1], None, [1])

    with pytest.raises(ValueError, match="same length"):
        compute_spec_decode_metrics([1, 2], [1], [1, 1])

    with pytest.raises(ValueError, match="same length"):
        compute_spec_decode_metrics([1, 2], [1, 1], [1, 1], non_padding_mask=[True])


def test_spec_decode_metrics_rejects_acceptance_above_draft_count():
    with pytest.raises(ValueError, match="cannot exceed"):
        compute_spec_decode_metrics([1], [2], [1])
