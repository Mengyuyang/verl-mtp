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

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch


def _load_module(module_name, relative_path, fake_modules):
    module_path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(module)
    return module


def _load_npu_vllm_patch(*, npu_available=False, fused_moe=None):
    """Import the patch without requiring torch_npu or a vLLM installation."""

    fake_verl = types.ModuleType("verl")
    fake_verl.__path__ = []
    fake_utils = types.ModuleType("verl.utils")
    fake_utils.__path__ = []
    fake_device = types.ModuleType("verl.utils.device")
    fake_device.is_torch_npu_available = lambda check_device=False: npu_available

    fake_modules = {
        "verl": fake_verl,
        "verl.utils": fake_utils,
        "verl.utils.device": fake_device,
    }
    if npu_available:
        # Execute the module-level branch that used to read
        # FusedMoE.weight_loader unconditionally and fail on a factory.
        fake_torch_npu = types.ModuleType("torch_npu")
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.__path__ = []
        fake_vllm.__version__ = "0.24.0"

        fake_model_executor = types.ModuleType("vllm.model_executor")
        fake_model_executor.__path__ = []
        fake_layers = types.ModuleType("vllm.model_executor.layers")
        fake_layers.__path__ = []
        fake_fused_moe = types.ModuleType("vllm.model_executor.layers.fused_moe")
        fake_fused_moe.FusedMoE = fused_moe

        fake_rotary = types.ModuleType("vllm.model_executor.layers.rotary_embedding")
        fake_rotary.__path__ = []
        fake_rotary_common = types.ModuleType("vllm.model_executor.layers.rotary_embedding.common")
        fake_rotary_common.ApplyRotaryEmb = type("ApplyRotaryEmb", (), {})

        fake_modules.update(
            {
                "torch_npu": fake_torch_npu,
                "vllm": fake_vllm,
                "vllm.model_executor": fake_model_executor,
                "vllm.model_executor.layers": fake_layers,
                "vllm.model_executor.layers.fused_moe": fake_fused_moe,
                "vllm.model_executor.layers.rotary_embedding": fake_rotary,
                "vllm.model_executor.layers.rotary_embedding.common": fake_rotary_common,
            }
        )

    return _load_module(
        "test_npu_vllm_patch",
        "verl/utils/vllm/npu_vllm_patch.py",
        fake_modules,
    )


def test_factory_fused_moe_api_is_an_intentional_noop():
    patch_module = _load_npu_vllm_patch()

    def fused_moe_factory(*args, **kwargs):
        return args, kwargs

    # Even a future factory that exposes a callable with this name must not
    # receive the legacy class wrapper: it has no FusedMoE instance semantics.
    def factory_loader(*args, **kwargs):
        return args, kwargs

    fused_moe_factory.weight_loader = factory_loader

    assert patch_module._patch_legacy_fused_moe_weight_loader(fused_moe_factory) is False
    assert fused_moe_factory.weight_loader is factory_loader


def test_npu_module_import_accepts_factory_fused_moe_api():
    def fused_moe_factory(*args, **kwargs):
        return args, kwargs

    _load_npu_vllm_patch(npu_available=True, fused_moe=fused_moe_factory)
    assert not hasattr(fused_moe_factory, "weight_loader")


def test_legacy_wrapper_is_idempotent_and_preserves_behavior():
    patch_module = _load_npu_vllm_patch()

    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape
            self.transpose_calls = []

        def transpose(self, dim1, dim2):
            self.transpose_calls.append((dim1, dim2))
            shape = list(self.shape)
            shape[dim1], shape[dim2] = shape[dim2], shape[dim1]
            return FakeTensor(tuple(shape))

    class FakeParameter:
        def __init__(self, data):
            self.data = data

        @property
        def shape(self):
            return self.data.shape

    class LegacyFusedMoE:
        def __init__(self):
            self.hidden_size = 3
            self.calls = []

        def weight_loader(
            self,
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            self.calls.append((param, loaded_weight, weight_name, shard_id, expert_id, return_success))
            return return_success

    original_loader = LegacyFusedMoE.weight_loader
    assert patch_module._patch_legacy_fused_moe_weight_loader(LegacyFusedMoE) is True
    wrapped_loader = LegacyFusedMoE.weight_loader
    assert wrapped_loader.__wrapped__ is original_loader

    # Installing twice must not stack two layout transposes.
    assert patch_module._patch_legacy_fused_moe_weight_loader(LegacyFusedMoE) is True
    assert LegacyFusedMoE.weight_loader is wrapped_loader

    original_data = FakeTensor((2, 3, 4))
    param = FakeParameter(original_data)
    layer = LegacyFusedMoE()
    loaded_weight = object()
    result = layer.weight_loader(param, loaded_weight, "gate_proj.weight", "w1", 7, return_success=True)

    assert original_data.transpose_calls == [(1, 2)]
    assert param.data.shape == (2, 4, 3)
    assert result is True
    assert layer.calls == [(param, loaded_weight, "gate_proj.weight", "w1", 7, True)]
