# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import enum
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_weight_update_utils():
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm_rollout/weight_update_utils.py"
    spec = importlib.util.spec_from_file_location("weight_update_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


_weight_update_utils = _load_weight_update_utils()
apply_buffer_updates = _weight_update_utils.apply_buffer_updates
split_buffer_updates = _weight_update_utils.split_buffer_updates


def _load_vllm_rollout_utils():
    """Load vllm_rollout/utils.py with heavyweight deps stubbed.

    Injected ``sys.modules`` entries are restored afterwards so the fakes do not
    leak into other tests; the loaded module keeps working since it binds the
    names it needs at import time.
    """
    module_name = "verl.workers.rollout.vllm_rollout.utils"
    module_path = _REPO_ROOT / "verl/workers/rollout/vllm_rollout/utils.py"

    fake_outputs = types.ModuleType("vllm.outputs")

    class _FakeRequestOutput:
        pass

    fake_outputs.RequestOutput = _FakeRequestOutput
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.outputs = fake_outputs

    fake_vllm_third_party = types.ModuleType("verl.third_party.vllm")
    fake_vllm_third_party.VLLM_SLEEP_LEVEL = 1
    fake_vllm_third_party.get_version = lambda pkg: "0.8.0"

    fake_vllm_utils = types.ModuleType("verl.utils.vllm")

    class _FakeTensorLoRARequest:
        pass

    class _FakeVLLMHijack:
        @staticmethod
        def hijack():
            return None

    fake_vllm_utils.TensorLoRARequest = _FakeTensorLoRARequest
    fake_vllm_utils.VLLMHijack = _FakeVLLMHijack

    fake_vllm_patch = types.ModuleType("verl.utils.vllm.patch")
    fake_vllm_patch.patch_vllm_moe_model_weight_loader = lambda model: None

    fake_device = types.ModuleType("verl.utils.device")
    fake_device.is_npu_available = False

    fake_vllm_fp8 = types.ModuleType("verl.utils.vllm.vllm_fp8_utils")
    fake_vllm_fp8.apply_vllm_fp8_patches = lambda: None
    fake_vllm_fp8.is_fp8_model = lambda config: False
    fake_vllm_fp8.load_quanted_weights = lambda weights, runner, is_drafter=False: weights

    fake_platform = types.ModuleType("verl.plugin.platform")
    fake_platform.get_platform = lambda: None

    fakes = {
        "vllm": fake_vllm,
        "vllm.outputs": fake_outputs,
        "verl.third_party.vllm": fake_vllm_third_party,
        "verl.utils.vllm": fake_vllm_utils,
        "verl.utils.vllm.patch": fake_vllm_patch,
        "verl.utils.vllm.vllm_fp8_utils": fake_vllm_fp8,
        "verl.utils.device": fake_device,
        "verl.plugin.platform": fake_platform,
        "verl.workers.rollout.vllm_rollout.weight_update_utils": _weight_update_utils,
    }

    saved = {name: sys.modules.get(name) for name in fakes}
    try:
        sys.modules.update(fakes)
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


_vllm_rollout_utils = _load_vllm_rollout_utils()
vLLMColocateWorkerExtension = _vllm_rollout_utils.vLLMColocateWorkerExtension


class _ToyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(4, dtype=torch.float32))


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_ToyBlock()])


class _FakeVllmConfig:
    def __init__(self, speculative_config=None):
        self.speculative_config = speculative_config


class _FakeModelRunner:
    def __init__(self, inner_model, speculative_config=None):
        self.model = inner_model
        self.vllm_config = _FakeVllmConfig(speculative_config=speculative_config)


def test_split_buffer_updates_routes_registered_buffers():
    model = _ToyModel()
    weights = [
        ("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32)),
    ]

    param_updates, buffer_updates, named_buffers = split_buffer_updates(model, weights)

    assert [name for name, _ in param_updates] == ["model.layers.0.linear.weight"]
    assert [name for name, _ in buffer_updates] == ["model.layers.0.e_score_correction_bias"]
    assert "model.layers.0.e_score_correction_bias" in named_buffers


def test_apply_buffer_updates_copies_buffer_values():
    model = _ToyModel()
    updates = [("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32) + 1)]

    loaded = apply_buffer_updates(model, updates)

    assert loaded == 1
    torch.testing.assert_close(
        model.model.layers[0].e_score_correction_bias, torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    )


def test_apply_buffer_updates_ignores_non_buffer_weights():
    model = _ToyModel()
    weights = [("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32))]

    loaded = apply_buffer_updates(model, weights)

    assert loaded == 0
    assert torch.count_nonzero(model.model.layers[0].e_score_correction_bias) == 0


def test_vllm_update_weights_loads_params_and_buffers():
    model = _ToyModel()
    loaded_param_names = []
    apply_named_buffers = []

    def _fake_load_weights(weights):
        loaded_param_names.extend(name for name, _ in weights)

    model.load_weights = _fake_load_weights

    original_apply_buffer_updates = _vllm_rollout_utils.apply_buffer_updates

    def _spy_apply_buffer_updates(inner_model, buffer_updates, named_buffers=None):
        apply_named_buffers.append(named_buffers)
        return original_apply_buffer_updates(inner_model, buffer_updates, named_buffers=named_buffers)

    _vllm_rollout_utils.apply_buffer_updates = _spy_apply_buffer_updates

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = _FakeModelRunner(model)

    weights = [
        ("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32) + 5),
    ]

    try:
        worker._update_weights(weights, peft_config=None, base_sync_done=False)
    finally:
        _vllm_rollout_utils.apply_buffer_updates = original_apply_buffer_updates

    assert loaded_param_names == ["model.layers.0.linear.weight"]
    assert apply_named_buffers and apply_named_buffers[0] is not None
    torch.testing.assert_close(
        model.model.layers[0].e_score_correction_bias, torch.tensor([5, 6, 7, 8], dtype=torch.float32)
    )


def test_vllm_update_weights_syncs_buffers_to_mtp_drafter():
    """When an MTP drafter is synced, its registered buffers must be updated too."""
    main_model = _ToyModel()
    drafter_model = _ToyModel()
    main_model.load_weights = lambda weights: None
    drafter_model.load_weights = lambda weights: None

    class _SpecConfig:
        method = "mtp"
        draft_model_config = object()

    class _Drafter:
        def __init__(self, m):
            self.model = m

    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = _FakeModelRunner(main_model, speculative_config=_SpecConfig())
    worker.model_runner.drafter = _Drafter(drafter_model)

    weights = [
        ("model.layers.0.linear.weight", torch.ones(4, 4, dtype=torch.float32)),
        ("model.layers.0.e_score_correction_bias", torch.arange(4, dtype=torch.float32) + 5),
    ]

    worker._update_weights(weights, peft_config=None, base_sync_done=False)

    expected = torch.tensor([5, 6, 7, 8], dtype=torch.float32)
    torch.testing.assert_close(main_model.model.layers[0].e_score_correction_bias, expected)
    torch.testing.assert_close(drafter_model.model.layers[0].e_score_correction_bias, expected)


def _run_with_fake_modules(fakes, fn):
    """Temporarily install lightweight modules needed by a CPU-only test."""
    saved = {name: sys.modules.get(name) for name in fakes}
    try:
        sys.modules.update(fakes)
        return fn()
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _make_standard_npu_reload_fakes(
    events,
    bucket_names=("bucket_1", "bucket_2"),
    device_type="npu",
    initialize_error=None,
    finalize_error=None,
    reload_api_available=True,
    receive_impl=None,
):
    """Build fake vLLM modules for the standard NPU online-reload lifecycle."""

    class _FakeBucketedWeightReceiver:
        def __init__(self, **kwargs):
            events.append("receiver:init")

        def receive_weights(self, on_bucket_received):
            if receive_impl is not None:
                receive_impl(on_bucket_received)
                return
            for bucket_name in bucket_names:
                on_bucket_received([(bucket_name, torch.zeros(1))])

    fake_vllm = types.ModuleType("vllm")
    fake_platforms = types.ModuleType("vllm.platforms")
    fake_platforms.current_platform = types.SimpleNamespace(device_type=device_type)
    fake_model_executor = types.ModuleType("vllm.model_executor")
    fake_model_loader = types.ModuleType("vllm.model_executor.model_loader")
    fake_model_loader_reload = types.ModuleType("vllm.model_executor.model_loader.reload")
    fake_model_loader_utils = types.ModuleType("vllm.model_executor.model_loader.utils")
    fake_bucket_transfer = types.ModuleType("verl.workers.rollout.vllm_rollout.bucketed_weight_transfer")

    fake_vllm.platforms = fake_platforms
    fake_vllm.model_executor = fake_model_executor
    fake_model_executor.model_loader = fake_model_loader
    fake_model_loader.reload = fake_model_loader_reload
    fake_model_loader.utils = fake_model_loader_utils
    fake_bucket_transfer.BucketedWeightReceiver = _FakeBucketedWeightReceiver

    def _initialize_layerwise_reload(model):
        events.append(f"initialize:{model._test_reload_name}")
        if initialize_error is not None:
            raise initialize_error

    def _finalize_layerwise_reload(model, model_config):
        events.append(f"finalize:{model._test_reload_name}")
        if finalize_error is not None:
            raise finalize_error

    if reload_api_available:
        fake_model_loader_reload.initialize_layerwise_reload = _initialize_layerwise_reload
        fake_model_loader_reload.finalize_layerwise_reload = _finalize_layerwise_reload

    return {
        "vllm": fake_vllm,
        "vllm.platforms": fake_platforms,
        "vllm.model_executor": fake_model_executor,
        "vllm.model_executor.model_loader": fake_model_loader,
        "vllm.model_executor.model_loader.reload": fake_model_loader_reload,
        "vllm.model_executor.model_loader.utils": fake_model_loader_utils,
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer": fake_bucket_transfer,
    }, fake_model_loader_utils


def _build_standard_reload_worker(main_model, drafter_model=None, draft_model_config="draft_config"):
    class _FakeCUDAGraphMode(enum.Enum):
        NONE = 0
        FULL = 1

    class _SpecConfig:
        method = "mtp"

        def __init__(self, config):
            self.draft_model_config = config

    class _Drafter:
        def __init__(self, model):
            self.model = model

    spec_config = _SpecConfig(draft_model_config) if drafter_model is not None else None
    worker = object.__new__(vLLMColocateWorkerExtension)
    worker.model_runner = _FakeModelRunner(main_model, speculative_config=spec_config)
    worker.model_runner.vllm_config.model_config = types.SimpleNamespace(enforce_eager=False)
    worker.model_runner.vllm_config.compilation_config = types.SimpleNamespace(cudagraph_mode=_FakeCUDAGraphMode.FULL)
    main_model._test_reload_name = "target"
    if drafter_model is not None:
        worker.model_runner.drafter = _Drafter(drafter_model)
        drafter_model._test_reload_name = "drafter"
    worker.device = torch.device("cpu")
    worker.local_rank = 0
    worker._is_qat_model = False
    worker._is_modelopt_qat = False
    worker._get_zmq_handle = lambda: "ipc://cpu-test"

    # The hook is owned by the matching vLLM-Ascend worker. veRL only requires
    # it to be callable before mutation and must not inspect backend modules or
    # quant_method attributes to decide whether the transaction is safe.
    worker.prepare_model_for_native_layerwise_reload = lambda _model: None
    return worker


@pytest.mark.parametrize(
    "has_mtp_drafter,use_standard_weight_load,is_qat_model,is_modelopt_qat,expected",
    [
        pytest.param(True, True, False, False, True, id="standard-mtp-pair"),
        pytest.param(False, True, False, False, False, id="standard-non-mtp"),
        pytest.param(True, False, False, False, False, id="non-standard-mtp-pair"),
        pytest.param(True, True, True, False, False, id="compressed-tensors-qat-mtp-pair"),
        pytest.param(True, True, False, True, False, id="modelopt-qat-mtp-pair"),
    ],
)
def test_native_npu_mtp_selector_has_narrow_scope(
    has_mtp_drafter, use_standard_weight_load, is_qat_model, is_modelopt_qat, expected
):
    target = _ToyModel()
    drafter = _ToyModel() if has_mtp_drafter else None
    worker = _build_standard_reload_worker(target, drafter)
    worker._is_qat_model = is_qat_model
    worker._is_modelopt_qat = is_modelopt_qat

    assert worker._uses_native_npu_mtp_reload(use_standard_weight_load) is expected


def test_common_model_iterators_preserve_existing_target_drafter_occurrences():
    """Native-only deduplication must not change CUDA or legacy iterators."""
    shared_top_level_model = _ToyModel()
    worker = _build_standard_reload_worker(shared_top_level_model, shared_top_level_model)

    assert list(worker._iter_all_models()) == [shared_top_level_model, shared_top_level_model]
    assert list(worker._iter_all_models_with_config()) == [
        (shared_top_level_model, worker.model_runner.vllm_config.model_config),
        (shared_top_level_model, "draft_config"),
    ]


@pytest.mark.parametrize("execution_mode", ["graph", "eager", "cudagraph_none"])
def test_standard_npu_reload_allows_official_mtp_shared_submodules(execution_mode):
    """Target/drafter use one native transaction in graph and non-graph modes."""
    events = []
    target = _ToyModel()
    drafter = _ToyModel()
    shared_embedding = torch.nn.Embedding(8, 4)
    target.model.embed_tokens = shared_embedding
    drafter.model.embed_tokens = shared_embedding
    target.load_weights = lambda weights: events.append("load:target")
    drafter.load_weights = lambda weights: events.append("load:drafter")
    worker = _build_standard_reload_worker(target, drafter)
    if execution_mode == "eager":
        worker.model_runner.vllm_config.model_config.enforce_eager = True
    elif execution_mode == "cudagraph_none":
        graph_mode_type = type(worker.model_runner.vllm_config.compilation_config.cudagraph_mode)
        worker.model_runner.vllm_config.compilation_config.cudagraph_mode = graph_mode_type.NONE

    fakes, _ = _make_standard_npu_reload_fakes(events, bucket_names=("bucket",))
    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert target.model.embed_tokens is drafter.model.embed_tokens
    assert events == [
        "initialize:target",
        "initialize:drafter",
        "receiver:init",
        "load:target",
        "load:drafter",
        "finalize:target",
        "finalize:drafter",
    ]


def test_standard_npu_reload_validates_mtp_draft_config_before_mutation(caplog):
    events = []
    main_model = _ToyModel()
    drafter_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model, drafter_model, draft_model_config=None)
    worker._load_weights_with_native_layerwise = lambda *args, **kwargs: events.append("load")

    fakes, _ = _make_standard_npu_reload_fakes(events)
    original_patch_loader = _vllm_rollout_utils.patch_vllm_moe_model_weight_loader
    _vllm_rollout_utils.patch_vllm_moe_model_weight_loader = lambda model: events.append("patch")
    try:
        with caplog.at_level("ERROR"):
            with pytest.raises(RuntimeError, match="draft_model_config is missing"):
                _run_with_fake_modules(fakes, worker.update_weights_from_ipc)
    finally:
        _vllm_rollout_utils.patch_vllm_moe_model_weight_loader = original_patch_loader

    # Importing the receiver type is harmless; construction, layerwise
    # initialization, and bucket loading all happen only after preflight.
    assert events == []
    assert "before any layerwise reload or weight load" in caplog.text
    assert "model state was not changed" in caplog.text


def test_cuda_update_does_not_call_native_npu_dispatch():
    events = []
    main_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model)
    worker._update_weights = lambda *args, **kwargs: events.append("load")
    worker._uses_native_npu_mtp_reload = lambda *_args: pytest.fail("CUDA entered the NPU-only dispatch")
    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events, bucket_names=("bucket",), device_type="cuda"
    )
    fake_model_loader_utils.process_weights_after_loading = lambda *args, **kwargs: events.append("postprocess")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == ["receiver:init", "load", "postprocess"]


@pytest.mark.parametrize("forbidden_probe", ["cudagraph_mode", "enforce_eager"])
def test_cuda_direct_path_never_probes_npu_reload_state(forbidden_probe):
    events = []
    main_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model)
    worker._update_weights = lambda *args, **kwargs: events.append("load")

    class _GraphConfigTrap:
        @property
        def cudagraph_mode(self):
            raise AssertionError("CUDA path accessed NPU cudagraph_mode")

    class _ModelConfigTrap:
        @property
        def enforce_eager(self):
            raise AssertionError("CUDA path accessed NPU enforce_eager")

    if forbidden_probe == "cudagraph_mode":
        worker.model_runner.vllm_config.compilation_config = _GraphConfigTrap()
    else:
        worker.model_runner.vllm_config.model_config = _ModelConfigTrap()
    worker._uses_native_npu_mtp_reload = lambda *_args: pytest.fail("CUDA entered the NPU-only dispatch")

    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events, bucket_names=("bucket",), device_type="cuda"
    )
    fake_model_loader_utils.process_weights_after_loading = lambda *args, **kwargs: events.append("postprocess")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == ["receiver:init", "load", "postprocess"]


def test_cuda_standard_mtp_keeps_direct_parameter_buffer_and_postprocess_flow(monkeypatch):
    events = []
    target = _ToyModel()
    drafter = _ToyModel()
    shared_embedding = torch.nn.Embedding(8, 4)
    target.model.embed_tokens = shared_embedding
    drafter.model.embed_tokens = shared_embedding
    worker = _build_standard_reload_worker(target, drafter)

    parameter_value = torch.full((4, 4), 3.0)
    buffer_value = torch.arange(4, dtype=torch.float32) + 5

    def _receive_one_bucket(on_bucket_received):
        on_bucket_received(
            [
                ("model.layers.0.linear.weight", parameter_value),
                ("model.layers.0.e_score_correction_bias", buffer_value),
            ]
        )

    def _install_loader(model):
        def _load_weights(weights):
            names = [name for name, _ in weights]
            events.append(f"load:{model._test_reload_name}:{','.join(names)}")
            for name, value in weights:
                if name == "model.layers.0.linear.weight":
                    model.model.layers[0].linear.weight.data.copy_(value)

        model.load_weights = _load_weights

    _install_loader(target)
    _install_loader(drafter)

    original_apply = _vllm_rollout_utils.apply_buffer_updates

    def _spy_apply(model, updates, named_buffers=None):
        if updates:
            events.append(f"buffer:{model._test_reload_name}")
        return original_apply(model, updates, named_buffers=named_buffers)

    monkeypatch.setattr(_vllm_rollout_utils, "apply_buffer_updates", _spy_apply)
    monkeypatch.setattr(
        _vllm_rollout_utils,
        "patch_vllm_moe_model_weight_loader",
        lambda model: events.append(f"patch:{model._test_reload_name}"),
    )

    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events,
        device_type="cuda",
        receive_impl=_receive_one_bucket,
    )
    fake_model_loader_utils.process_weights_after_loading = lambda model, *_args: events.append(
        f"postprocess:{model._test_reload_name}"
    )

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert target.model.embed_tokens is drafter.model.embed_tokens
    assert events == [
        "patch:target",
        "patch:drafter",
        "receiver:init",
        "load:target:model.layers.0.linear.weight",
        "load:drafter:model.layers.0.linear.weight",
        "buffer:target",
        "buffer:drafter",
        "postprocess:target",
        "postprocess:drafter",
    ]
    torch.testing.assert_close(target.model.layers[0].linear.weight, parameter_value)
    torch.testing.assert_close(drafter.model.layers[0].linear.weight, parameter_value)
    torch.testing.assert_close(target.model.layers[0].e_score_correction_bias, buffer_value)
    torch.testing.assert_close(drafter.model.layers[0].e_score_correction_bias, buffer_value)


@pytest.mark.parametrize(
    "mode, expected_events",
    [
        pytest.param(
            "standard",
            [
                "patch:target",
                "patch:drafter",
                "receiver:init",
                "load",
                "postprocess:target",
                "postprocess:drafter",
            ],
            id="standard-mtp",
        ),
        pytest.param("lora", ["lora:remove", "receiver:init", "load"], id="lora"),
        pytest.param("fp8", ["receiver:init", "load"], id="fp8"),
        pytest.param(
            "qat",
            [
                "qat:prepare:target",
                "qat:prepare:drafter",
                "receiver:init",
                "load",
                "qat:post:target",
                "qat:post:drafter",
            ],
            id="compressed-tensors-qat-mtp",
        ),
        pytest.param(
            "modelopt",
            [
                "modelopt:prepare:target",
                "receiver:init",
                "load",
                "modelopt:post:target",
            ],
            id="modelopt-qat",
        ),
    ],
)
def test_cuda_update_modes_keep_legacy_dispatch(mode, expected_events, monkeypatch):
    """NPU native reload must be unreachable from every existing CUDA mode."""
    events = []
    target = _ToyModel()
    drafter = _ToyModel()
    worker = _build_standard_reload_worker(target, drafter)
    worker._is_qat_model = mode == "qat"
    worker._is_modelopt_qat = mode == "modelopt"
    worker._uses_native_npu_mtp_reload = lambda *_args: pytest.fail("CUDA entered the NPU-only dispatch")
    worker._update_weights = lambda *args, **kwargs: events.append("load")
    worker.remove_lora = lambda _lora_id: events.append("lora:remove")

    monkeypatch.setattr(_vllm_rollout_utils, "is_fp8_model", lambda _config: mode == "fp8")
    monkeypatch.setattr(
        _vllm_rollout_utils,
        "patch_vllm_moe_model_weight_loader",
        lambda model: events.append(f"patch:{model._test_reload_name}"),
    )

    fake_qat = types.ModuleType("verl.utils.qat")
    fake_qat.prepare_qat_for_load_weights = lambda model, **_kwargs: events.append(
        f"qat:prepare:{model._test_reload_name}"
    )
    fake_qat.manual_process_weights_after_loading = lambda model: events.append(f"qat:post:{model._test_reload_name}")

    fake_modelopt = types.ModuleType("verl.utils.modelopt")
    fake_modelopt.__path__ = []
    fake_modelopt_patch = types.ModuleType("verl.utils.modelopt.vllm_modelopt_patch")
    fake_modelopt_patch.prepare_modelopt_for_weight_reload = lambda model, **_kwargs: events.append(
        f"modelopt:prepare:{model._test_reload_name}"
    )
    fake_modelopt_patch.modelopt_process_weights_after_loading = lambda model: events.append(
        f"modelopt:post:{model._test_reload_name}"
    )

    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events,
        bucket_names=("bucket",),
        device_type="cuda",
    )
    fakes.update(
        {
            "verl.utils.qat": fake_qat,
            "verl.utils.modelopt": fake_modelopt,
            "verl.utils.modelopt.vllm_modelopt_patch": fake_modelopt_patch,
        }
    )
    fake_model_loader_utils.process_weights_after_loading = lambda model, *_args: events.append(
        f"postprocess:{model._test_reload_name}"
    )

    peft_config = {"r": 8} if mode == "lora" else None
    _run_with_fake_modules(
        fakes,
        lambda: worker.update_weights_from_ipc(
            peft_config=peft_config,
            base_sync_done=mode == "lora",
        ),
    )

    assert events == expected_events


def test_npu_eager_non_mtp_retains_direct_protocol_without_graph_config():
    events = []
    main_model = _ToyModel()
    main_model.load_weights = lambda weights: events.append("load:target")
    worker = _build_standard_reload_worker(main_model)
    worker.model_runner.vllm_config.model_config.enforce_eager = True
    # The eager native exception is scoped to an actual MTP target/drafter
    # transaction. A single model keeps the existing direct protocol.
    del worker.model_runner.vllm_config.compilation_config
    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events, bucket_names=("bucket",), device_type="npu"
    )
    fake_model_loader_utils.process_weights_after_loading = lambda *args, **kwargs: events.append("postprocess")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == ["receiver:init", "load:target", "postprocess"]


def test_npu_cudagraph_none_non_mtp_retains_direct_protocol():
    events = []
    main_model = _ToyModel()
    main_model.load_weights = lambda weights: events.append("load:target")
    worker = _build_standard_reload_worker(main_model)
    graph_mode_type = type(worker.model_runner.vllm_config.compilation_config.cudagraph_mode)
    worker.model_runner.vllm_config.compilation_config.cudagraph_mode = graph_mode_type.NONE
    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events, bucket_names=("bucket",), device_type="npu"
    )
    fake_model_loader_utils.process_weights_after_loading = lambda *args, **kwargs: events.append("postprocess")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == ["receiver:init", "load:target", "postprocess"]


@pytest.mark.parametrize("execution_mode", ["graph", "eager"])
def test_npu_mtp_canonicalizes_both_models_before_native_initialize(execution_mode):
    events = []
    target = _ToyModel()
    drafter = _ToyModel()
    target.load_weights = lambda weights: events.append("load:target")
    drafter.load_weights = lambda weights: events.append("load:drafter")
    worker = _build_standard_reload_worker(target, drafter)
    if execution_mode == "eager":
        worker.model_runner.vllm_config.model_config.enforce_eager = True

    def _prepare(model):
        events.append(f"prepare:{model._test_reload_name}")

    worker.prepare_model_for_native_layerwise_reload = _prepare
    fakes, _ = _make_standard_npu_reload_fakes(events, bucket_names=("bucket",), device_type="npu")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == [
        "prepare:target",
        "prepare:drafter",
        "initialize:target",
        "initialize:drafter",
        "receiver:init",
        "load:target",
        "load:drafter",
        "finalize:target",
        "finalize:drafter",
    ]


@pytest.mark.parametrize("execution_mode", ["graph", "eager"])
def test_npu_mtp_selection_does_not_scan_backend_quant_method(execution_mode):
    """A real MTP pair selects native reload without a veRL/backend attribute handshake."""
    events = []
    target = _ToyModel()
    drafter = _ToyModel()
    target.load_weights = lambda weights: events.append("load:target")
    drafter.load_weights = lambda weights: events.append("load:drafter")
    worker = _build_standard_reload_worker(target, drafter)
    if execution_mode == "eager":
        worker.model_runner.vllm_config.model_config.enforce_eager = True
    worker.prepare_model_for_native_layerwise_reload = lambda model: events.append(f"prepare:{model._test_reload_name}")

    fakes, _ = _make_standard_npu_reload_fakes(events, bucket_names=("bucket",), device_type="npu")
    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == [
        "prepare:target",
        "prepare:drafter",
        "initialize:target",
        "initialize:drafter",
        "receiver:init",
        "load:target",
        "load:drafter",
        "finalize:target",
        "finalize:drafter",
    ]


def test_npu_eager_non_mtp_retains_direct_load_protocol():
    """A non-MTP NPU worker keeps the upstream eager direct-load behavior."""
    events = []
    main_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model)
    worker.model_runner.vllm_config.model_config.enforce_eager = True
    worker._update_weights = lambda *args, **kwargs: events.append("load")
    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events, bucket_names=("bucket",), device_type="npu"
    )
    fake_model_loader_utils.process_weights_after_loading = lambda *args, **kwargs: events.append("postprocess")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == ["receiver:init", "load", "postprocess"]


def test_npu_graph_non_mtp_retains_direct_load_protocol():
    events = []
    main_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model)
    worker._update_weights = lambda *args, **kwargs: events.append("load")
    fakes, fake_model_loader_utils = _make_standard_npu_reload_fakes(
        events, bucket_names=("bucket",), device_type="npu"
    )
    fake_model_loader_utils.process_weights_after_loading = lambda *args, **kwargs: events.append("postprocess")

    _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == ["receiver:init", "load", "postprocess"]


def test_native_mtp_reload_requires_public_vllm_api_before_mutation(caplog):
    events = []
    worker = _build_standard_reload_worker(_ToyModel(), _ToyModel())
    fakes, _ = _make_standard_npu_reload_fakes(events, reload_api_available=False)

    with caplog.at_level("ERROR"):
        with pytest.raises(RuntimeError, match="public layerwise reload API"):
            _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == []
    assert "before any layerwise reload or weight load" in caplog.text


def test_native_reload_requires_backend_prepare_hook_before_mutation(caplog):
    events = []
    worker = _build_standard_reload_worker(_ToyModel(), _ToyModel())
    worker.prepare_model_for_native_layerwise_reload = None
    fakes, _ = _make_standard_npu_reload_fakes(events)

    with caplog.at_level("ERROR"):
        with pytest.raises(RuntimeError, match="matching veRL and vLLM-Ascend versions"):
            _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert events == []
    assert "model state was not changed" in caplog.text


def test_standard_npu_reload_rethrows_initialize_failure_and_poisons_worker(caplog):
    events = []
    main_model = _ToyModel()
    failure = ValueError("layerwise initialize failed")
    drafter_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model, drafter_model)
    worker._load_weights_with_native_layerwise = lambda *args, **kwargs: events.append("load")
    fakes, _ = _make_standard_npu_reload_fakes(events, initialize_error=failure)

    with caplog.at_level("ERROR"):
        with pytest.raises(ValueError, match="layerwise initialize failed") as exc_info:
            _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert exc_info.value is failure
    assert events == ["initialize:target"]
    assert worker._standard_npu_reload_failure == "ValueError: layerwise initialize failed"
    assert "must not be reused" in caplog.text


@pytest.mark.parametrize("failure_stage", ["load", "finalize"])
def test_standard_npu_reload_marks_worker_unusable_after_lifecycle_failure(failure_stage, caplog):
    events = []
    main_model = _ToyModel()
    drafter_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model, drafter_model)
    failure = RuntimeError(f"{failure_stage} failed")

    if failure_stage == "load":

        def _fail_load(*args, **kwargs):
            events.append("load")
            raise failure

        worker._load_weights_with_native_layerwise = _fail_load
    else:
        worker._load_weights_with_native_layerwise = lambda *args, **kwargs: events.append("load")

    fakes, _ = _make_standard_npu_reload_fakes(
        events,
        bucket_names=("bucket",),
        finalize_error=failure if failure_stage == "finalize" else None,
    )

    with caplog.at_level("ERROR"):
        with pytest.raises(RuntimeError, match=f"{failure_stage} failed") as exc_info:
            _run_with_fake_modules(fakes, worker.update_weights_from_ipc)

    assert exc_info.value is failure
    assert worker._standard_npu_reload_failure == f"RuntimeError: {failure_stage} failed"
    assert "must not be reused" in caplog.text
    if failure_stage == "load":
        assert events == ["initialize:target", "initialize:drafter", "receiver:init", "load"]
    else:
        assert events == ["initialize:target", "initialize:drafter", "receiver:init", "load", "finalize:target"]


def test_poisoned_standard_npu_worker_rejects_next_update_before_receiver():
    events = []
    main_model = _ToyModel()
    drafter_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model, drafter_model)
    failure = RuntimeError("bucket failed")

    def _fail_load(*args, **kwargs):
        events.append("load")
        raise failure

    worker._load_weights_with_native_layerwise = _fail_load
    fakes, _ = _make_standard_npu_reload_fakes(events, bucket_names=("bucket",))

    with pytest.raises(RuntimeError, match="bucket failed"):
        _run_with_fake_modules(fakes, worker.update_weights_from_ipc)
    first_attempt_events = list(events)

    with pytest.raises(RuntimeError, match="previous native NPU reload may have partially updated"):
        _run_with_fake_modules(
            fakes,
            lambda: worker.update_weights_from_ipc(peft_config={"rank": 8}, base_sync_done=True),
        )

    assert events == first_attempt_events


@pytest.mark.parametrize("execution_mode", ["graph", "eager", "cudagraph_none"])
def test_standard_npu_reload_has_stable_order_across_two_updates(execution_mode):
    """Protect two-model ordering across two graph or non-graph reloads."""
    events = []
    main_model = _ToyModel()
    drafter_model = _ToyModel()
    worker = _build_standard_reload_worker(main_model, drafter_model)
    if execution_mode == "eager":
        worker.model_runner.vllm_config.model_config.enforce_eager = True
    elif execution_mode == "cudagraph_none":
        graph_mode_type = type(worker.model_runner.vllm_config.compilation_config.cudagraph_mode)
        worker.model_runner.vllm_config.compilation_config.cudagraph_mode = graph_mode_type.NONE
    worker._load_weights_with_native_layerwise = lambda models, weights: events.append(f"load:{weights[0][0]}")

    fakes, _ = _make_standard_npu_reload_fakes(events)
    _run_with_fake_modules(
        fakes,
        lambda: (worker.update_weights_from_ipc(), worker.update_weights_from_ipc()),
    )

    one_update = [
        "initialize:target",
        "initialize:drafter",
        "receiver:init",
        "load:bucket_1",
        "load:bucket_2",
        "finalize:target",
        "finalize:drafter",
    ]
    assert events == one_update + one_update


def test_native_layerwise_loader_passes_complete_bucket_to_target_and_drafter():
    target = _ToyModel()
    drafter = _ToyModel()
    received = {"target": [], "drafter": []}
    target.load_weights = lambda weights: received["target"].extend(name for name, _ in weights)
    drafter.load_weights = lambda weights: received["drafter"].extend(name for name, _ in weights)
    bucket = [
        ("model.layers.0.linear.weight", torch.ones(4, 4)),
        ("model.layers.0.e_score_correction_bias", torch.ones(4)),
    ]

    vLLMColocateWorkerExtension._load_weights_with_native_layerwise([target, drafter], bucket)

    expected_names = ["model.layers.0.linear.weight", "model.layers.0.e_score_correction_bias"]
    assert received == {"target": expected_names, "drafter": expected_names}


def test_native_layerwise_loader_owns_data_from_reused_receiver_buffer():
    """A later IPC bucket must not overwrite data retained by vLLM reload."""
    model = _ToyModel()
    retained_weights = []
    model.load_weights = lambda weights: retained_weights.extend(weights)
    reused_buffer = torch.tensor([1.0])

    vLLMColocateWorkerExtension._load_weights_with_native_layerwise([model], [("first.weight", reused_buffer.view(1))])
    reused_buffer.fill_(2.0)
    vLLMColocateWorkerExtension._load_weights_with_native_layerwise([model], [("second.weight", reused_buffer.view(1))])
    reused_buffer.fill_(3.0)

    assert [name for name, _ in retained_weights] == ["first.weight", "second.weight"]
    torch.testing.assert_close(retained_weights[0][1], torch.tensor([1.0]))
    torch.testing.assert_close(retained_weights[1][1], torch.tensor([2.0]))
    assert retained_weights[0][1].untyped_storage().data_ptr() != reused_buffer.untyped_storage().data_ptr()
