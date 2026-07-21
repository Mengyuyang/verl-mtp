# veRL NPU MTP Native Reload 详细代码走读与试验说明

> 适用代码：`Mengyuyang/verl-mtp` 的 `main` 试用快照
>
> 核心 upstream 基线：`a07d3e32d2b40ec35e9514ebebd7361db4d6f554`
>
> 核心修复提交：`cbb9afe1fd5606ae414661286dbc68d7dfd51608`
>
> 依赖的 veRL PR #5599 提交：`a32d63538a765577f73b7f420c28cb0fe89f650e`
>
> 配套后端：`Mengyuyang/vllm-ascend-mtp` 的 `main`

本文面向三类读者：

1. 要在 Atlas A3 上验证 Qwen3.5-35B-A3B MTP graph/eager 的同事；
2. 要在代码检视会上解释这次修改的开发者；
3. 不熟悉 veRL、vLLM speculative decoding 或 Python 调用关系，但需要判断修改是否合理的评审者。

本文只解释本次 veRL 核心修复。公开仓库为了让旧试用用户继续 `git pull`，保留了早期
`main` 的历史祖先；正式看代码差异时不要比较公开仓库整个历史，而应使用：

```bash
git diff a07d3e32..cbb9afe1 -- \
  verl/workers/rollout/vllm_rollout/utils.py \
  tests/workers/rollout/test_vllm_weight_update_utils_on_cpu.py
```

核心 diff 只有两个文件：

| 文件 | 作用 | 核心提交统计 |
|---|---|---:|
| `verl/workers/rollout/vllm_rollout/utils.py` | NPU MTP target/drafter 权重更新事务 | 121 行变更 |
| `tests/workers/rollout/test_vllm_weight_update_utils_on_cpu.py` | CPU 单元测试和路径隔离验证 | 346 行新增 |

整体是 466 行新增、1 行删除；其中大部分是测试。没有新增环境变量、没有增加模型类、没有
修改 reward function、没有增加 Python 全局变量，也没有更改 CUDA/GPU MTP 的加载路径。

---

## 1. 一句话结论

本次修改不是“为 graph 模式单独写一套 load_weights”。它解决的是一个更基础的问题：

> 在 NPU MTP 在线训练中，每次 actor 权重更新后，rollout 的 target 和 drafter 必须在同一个
> vLLM layerwise reload 生命周期中切换到同一份新快照；Ascend 后端同时要保持 ACLGraph
> 捕获的运行时 storage 有效。

因此 graph 和 eager 走完全相同的 veRL 权重事务。两者的差别只发生在后续推理执行方式，
不应该改变权重同步语义。

---

## 2. 为什么 MTP 比普通 rollout 多一个同步对象

### 2.1 actor、target、drafter 分别是什么

- **actor**：训练侧模型。反向传播和优化器更新发生在这里。
- **target**：vLLM rollout 中的完整主模型。它负责验证 speculative token，保证最终采样分布正确。
- **drafter**：vLLM rollout 中的 MTP 草稿模型对象。它先提出未来若干 token 的候选路径。

普通非 speculative rollout 只有 actor 和 target 两份运行时权重。MTP rollout 又多了一份
drafter 运行对象，因此一次 actor 更新后，至少有以下一致性要求：

```text
actor step N 的权重
        │
        ├──同步──> target step N 快照
        │
        └──同步──> drafter step N 快照
```

如果 target 已经是 step N，而 drafter 仍是 step N-1，程序可能仍能生成文本，但候选质量、
接受率和吞吐会异常。更严重时，如果模型权重的布局或 storage 处于半更新状态，graph replay
可能继续读取旧 storage，看起来“同步成功”，实际推理仍使用旧值。

### 2.2 target 已经 forward，为什么还需要 drafter

target 对候选序列的一次 forward，是沿着 drafter 提供的候选前缀计算条件分布；它不是在没有
候选路径的情况下独立免费生成多个未来 token。第一个候选 token 被拒绝后，依赖该错误前缀的
后续 logits 也不能继续直接使用。因此：

- drafter 负责廉价地产生候选路径；
- target 负责验证该路径；
- 两者都必须属于同一个 actor 权重快照。

---

## 3. 最初问题为什么从接受率异常暴露出来

这次问题的入口是 speculative acceptance 异常，而不是 reward function 本身。接受率异常提示：

1. drafter 产生的候选与 target 分布严重不一致；
2. target/drafter 可能没有加载同一轮 actor 权重；
3. 权重名字可能映射到了错误的参数；
4. Ascend FusedMoE post-load 转换可能替换了 `Parameter` 或底层 storage；
5. ACLGraph 可能仍 replay 捕获时的旧 storage。

reward 为 0 只是后续实验中观察到的现象，不能单独证明 MTP 权重同步失败。reward 同时受数据、
生成格式和 reward function 影响；接受率、权重更新日志、第二轮 rollout 是否成功以及参数/storage
一致性才是更直接的定位证据。

---

## 4. graph 模式为什么更容易暴露 storage 问题

Python 层可以执行：

```python
layer.weight = torch.nn.Parameter(new_tensor)
```

此时 `layer.weight` 属性已经指向新对象。但 ACLGraph 在 capture 时记录的可能是旧 tensor 的
底层地址。后续 replay 不会因为 Python 属性换了对象就自动改为读取新地址。

可以把它理解为：

```text
Python 模型属性 ──重新绑定──> 新 Parameter / 新 storage

ACLGraph replay ──仍保存──> 旧 storage 地址
```

所以日志里 `load_weights()` 返回成功，不等于 graph 真正消费了新权重。正确方案需要 vLLM 的
layerwise reload 生命周期和 vLLM-Ascend 的 storage/layout 恢复能力配合，而不是在 veRL 中
直接硬编码 `w13_weight.transpose(...)` 或手工替换 Ascend 参数。

---

## 5. 三个仓库的职责边界

### 5.1 veRL：负责一次完整权重更新事务

veRL 知道：

- actor 权重从 IPC/ZMQ 何时到达；
- target 和 drafter 都要同步；
- 哪些路径是 LoRA、FP8、QAT 或普通 BF16；
- 一次更新什么时候开始、什么时候完成、失败后是否允许继续。

因此本次修改放在 `vLLMColocateWorkerExtension.update_weights_from_ipc()` 附近。

### 5.2 vLLM：提供通用 layerwise reload 生命周期

使用的是 vLLM 公共 API：

```python
initialize_layerwise_reload(model)
finalize_layerwise_reload(model, model_config)
```

veRL 不复制或重写 vLLM 的 reload 类，只负责对 target/drafter 调用公共生命周期。

### 5.3 vLLM-Ascend：处理后端专属 storage 和 FusedMoE 布局

vLLM-Ascend 配套仓库提供：

```python
prepare_model_for_native_layerwise_reload(model)
```

它负责 checkpoint layout、runtime layout、FusedMoE transpose、`weight_loader` 属性和 ACLGraph
storage 稳定性。这些语义不应该进入 veRL。

### 5.4 #5599 合入后，为什么 vLLM-Ascend 不需要“因为 #5599”再改一次

#5599 修改的是 veRL 接收侧权重名字、`.base_layer`、IPC bucket 生命周期和普通权重同步路径。
它不处理 Ascend FusedMoE storage。因此本次只重构 veRL 代码去复用 #5599；已有
vLLM-Ascend 后端修复继续保留，但不需要因 #5599 额外增加一套逻辑。

---

## 6. #5599 提供了什么，本次又补了什么

#5599 已经提供：

- `_iter_normalized_base_sync_weights()`：把训练侧名字映射到 vLLM 接收侧名字；
- `_adapt_weight_names_for_model()`：target 有 LoRA `base_layer` 而 drafter 没有时分别适配；
- IPC tensor clone 选项；
- 普通单模型的 `reload_weights` streaming 路径；
- MTP 情况下不进入只处理主模型的标准 `reload_weights`。

关键点在最后一项。#5599 中的 `_maybe_reload_standard_weights_from_ipc()` 明确写着：

```python
if self._use_mtp_drafter_weight_sync():
    return False
```

因为标准 `reload_weights` 只面向主模型，不能保证额外的 MTP drafter 与 target 共享同一事务。
返回 `False` 后，MTP 会落到原有 bucket callback 的直接 `model.load_weights()` 路径。这个 fallback
在普通情形可用，但无法表达 NPU target/drafter 共同的 native layerwise lifecycle。

本次补上的正是这一个窄路径：

```text
NPU + MTP + 普通非量化全量权重更新
                │
                └──> target/drafter native layerwise reload transaction
```

其他路径继续使用 #5599 及原 upstream 行为。

---

## 7. 完整调用链

```text
训练侧 actor 完成 optimizer step
  │
  └─ IPC/ZMQ bucket 发送权重
       │
       └─ vLLMColocateWorkerExtension.update_weights_from_ipc()
            │
            ├─ 判断 current_platform.device_type == "npu"
            ├─ 判断 speculative_config.method == "mtp"
            ├─ 排除 LoRA 增量、FP8、QAT、ModelOpt QAT
            │
            └─ _update_weights_from_ipc_with_native_npu_reload()
                 │
                 ├─ 收集 (target, target_config)
                 ├─ 收集 (drafter, draft_model_config)
                 ├─ 检查 vLLM 公共 reload API
                 ├─ 检查 vLLM-Ascend prepare hook
                 ├─ 恢复 target/drafter 的 MoE weight_loader
                 ├─ backend prepare：target、drafter
                 ├─ initialize：target、drafter
                 ├─ 接收每个 IPC bucket
                 │    ├─ 名字规范化
                 │    ├─ clone 脱离复用 buffer
                 │    ├─ parameter / buffer 分流
                 │    ├─ target.load_weights()
                 │    └─ drafter.load_weights()
                 ├─ finalize：target、drafter（各用自己的 config）
                 ├─ 更新 target/drafter registered buffers
                 └─ 成功返回；不再执行旧 post-process 路径
```

`enforce_eager` 没出现在分发条件中，这是有意设计。权重事务不应因为推理是否 capture graph 而
改变；单元测试也分别以 graph/eager 配置验证相同事件顺序。

---

## 8. 新增函数逐段走读

### 8.1 `_get_native_npu_reload_models_with_config()`

位置：`verl/workers/rollout/vllm_rollout/utils.py`

核心逻辑：

```python
target_model = self.model_runner.model
models_with_config = [(target_model, self.model_runner.vllm_config.model_config)]
```

首先保存 target 和 target 自己的 config。之所以返回 `(model, config)`，不是只返回 model，
是因为 `finalize_layerwise_reload()` 必须用对应模型的 config 恢复权重和 post-load 状态。

当 `_use_mtp_drafter_weight_sync()` 为真时：

1. 获取 `speculative_config.draft_model_config`；
2. 缺失则在任何模型 mutation 前报错；
3. 获取 `model_runner.drafter.model`；
4. 如果 drafter 不是 target 同一个对象，再加入列表。

`drafter_model is not target_model` 是对象身份判断，避免某些测试或特殊封装把同一模型对象加载两次。

### 8.2 `_uses_native_npu_mtp_reload(use_standard_weight_load)`

这个函数只判断“业务类型”，平台判断在外层进行。进入条件同时要求：

- 是普通全量权重更新；
- 不是 QAT；
- 不是 ModelOpt QAT；
- speculative method 是 `mtp`；
- 实际存在 drafter model。

外层再加：

```python
if is_npu_platform and self._uses_native_npu_mtp_reload(...):
```

两层组合确保 CUDA/GPU MTP 不会进入此路径。

### 8.3 `_raise_if_native_npu_reload_failed()`

native reload 不是数据库事务。一旦 `initialize` 或加载过程已经改变一部分模型，后续异常无法可靠
回滚为“全部旧权重”或“全部新权重”。因此第一次 mutation 后失败时记录：

```python
self._native_npu_reload_failure = "异常类型: 异常信息"
```

同一个 worker 的下一次更新会要求重建 worker，而不是静默 fallback。否则可能出现：

- target 一部分层为新权重；
- drafter 仍为旧权重；
- buffer 和 parameter 不属于同一快照；
- graph storage 已经进入未知状态。

这是 fail-stop，不是自动恢复机制。

### 8.4 `_load_weights_with_native_layerwise()`

该函数处理一个收到的 IPC bucket。

#### 第一步：在接收侧规范化名字并取得 tensor 所有权

```python
owned_weights = list(
    self._iter_normalized_base_sync_weights(weights, clone_tensors=True)
)
```

这里直接复用 #5599 的接收侧名字规范化，不再维护第二套名字替换逻辑。

`clone_tensors=True` 很重要：bucket receiver 可能复用一块接收 buffer。vLLM layerwise loader 可能在
一层参数收齐前保留 tensor 引用。如果不 clone，下一 bucket 覆盖接收 buffer 后，前一引用看到的
内容也会改变。

当前实现每个输入 tensor clone 一次，然后把该只读源同时交给 target 和 drafter 的 loader；没有为
两个模型各复制一份完整 checkpoint。vLLM loader 的契约是从输入权重拷贝到模型参数，而不是原地
修改 checkpoint tensor。FP8/QAT 等特殊 loader 已由 selector 排除。

#### 第二步：parameter 和 registered buffer 分流

```python
param_updates, buffer_updates, _ = split_buffer_updates(
    self.model_runner.model, owned_weights
)
deferred_buffer_updates.extend(buffer_updates)
```

例如模型 parameter 与 `e_score_correction_bias` 这类 registered buffer 的生命周期不同。
parameter 进入 layerwise loader；buffer 暂存到整个 target/drafter finalize 完成以后再更新。

#### 第三步：按模型名字空间分别适配

```python
for model in models:
    model_updates = self._adapt_weight_names_for_model(model, param_updates)
    model.load_weights(model_updates)
```

典型情况：

| 同一个逻辑权重 | target 实际名字 | drafter 实际名字 |
|---|---|---|
| linear weight | `linear.base_layer.weight` | `linear.weight` |

不能把 target 已解析好的最终字符串原样强塞给 drafter。先做公共接收侧解析，再针对每个运行模型
适配 `.base_layer`，才能避免 `experts.w13_base_layer.weight` 等错误名字。

### 8.5 `_update_weights_from_ipc_with_native_npu_reload()`

这是核心事务函数。

#### 阶段 A：mutation 前验证

函数先完成：

1. target/drafter config 验证；
2. vLLM `initialize_layerwise_reload/finalize_layerwise_reload` 导入验证；
3. vLLM-Ascend `prepare_model_for_native_layerwise_reload` callable 验证。

这些检查必须发生在 `prepare` 和 `initialize` 之前。如果缺能力，应保持模型完全未变并清楚报错。

#### 阶段 B：刷新 `weight_loader`

```python
for model in models:
    patch_vllm_moe_model_weight_loader(model)
```

在线 worker 创建到实际更新之间可能经历 sleep/wake、Parameter view 重建或 post-load 转换，
`weight_loader` 属性可能丢失。这里在真正 reload 前同时刷新 target 和 drafter。

这一步也解释了曾经的：

```text
function object has no attribute weight_loader
```

修复原则不是把任意 function 当 parameter 打补丁，而是在正确的 live model 上、正确的生命周期点
重新绑定 loader，并由 vLLM-Ascend 在布局 view 转换时继续保存 callable loader 属性。

#### 阶段 C：进入正确 vLLM config 上下文

```python
with set_current_vllm_config(self.model_runner.vllm_config):
```

一些 loader/post-process 通过当前 vLLM config 获取模型和量化语义。缺少上下文可能使异步更新与
初始化路径使用不同配置。

#### 阶段 D：先 prepare 全部模型，再 initialize 全部模型

顺序是：

```text
prepare target
prepare drafter
initialize target
initialize drafter
```

`prepare` 是 vLLM-Ascend 后端能力，用于把 Ascend FusedMoE 参数恢复到 native reload 能理解的
runtime/checkpoint layout，同时保持底层 storage 合法。veRL 不知道具体 transpose 或 NZ 细节。

#### 阶段 E：接收并加载所有 bucket

每个 bucket 都调用上一节的 `_load_weights_with_native_layerwise()`，因此 target/drafter 使用同一份
owned source snapshot，并分别做名字适配。

#### 阶段 F：分别 finalize

```python
for model, model_config in models_with_config:
    finalize_layerwise_reload(model, model_config)
```

target 和 drafter 结构相关但不是同一个 runtime model，也不应共享错误的 model config。

#### 阶段 G：最后更新 buffers

```python
main_named_buffers = dict(self.model_runner.model.named_buffers())
self._apply_buffer_updates_all_models(...)
```

`initialize_layerwise_reload` 可能暂时把 registered buffer 替换成 meta tensor；过早 `copy_` 的值可能
在 finalize 恢复原 storage 时丢失。因此必须等两个模型都 finalize 后，重新获取 live
`named_buffers()` 并更新 target/drafter。

#### 阶段 H：失败后 poison worker

一旦进入 mutation 区域，任意异常都会设置 `_native_npu_reload_failure`。下一次调用在接收新 bucket
之前直接失败，要求上层重建 worker。

### 8.6 `update_weights_from_ipc()` 的窄分发

新增分发只有：

```python
is_npu_platform = current_platform.device_type == "npu"

if is_npu_platform and self._uses_native_npu_mtp_reload(use_standard_weight_load):
    self._update_weights_from_ipc_with_native_npu_reload(...)
    return
```

最后的 `return` 防止 native transaction 完成后再次进入旧 receiver/post-process 路径，避免同一批
权重加载两次。

---

## 9. 修改前后最关键的行为差异

### 修改前（包含 #5599 的 upstream）

```text
MTP detected
  └─ standard reload_weights 只处理 main model，因此返回 False
       └─ fallback 到逐 bucket _update_weights()
            ├─ target.load_weights()
            ├─ drafter.load_weights()
            └─ 最后统一 process_weights_after_loading()
```

问题不是“完全没同步 drafter”，而是 NPU MTP 缺少围绕两个模型的 native layerwise 生命周期。

### 修改后

```text
NPU MTP standard full-weight update detected
  └─ native transaction
       ├─ target/drafter prepare
       ├─ target/drafter initialize
       ├─ 同一 bucket snapshot 加载两者
       ├─ target/drafter finalize
       └─ finalize 后更新两者 buffers
```

CUDA、非 MTP NPU、LoRA、FP8、QAT、ModelOpt QAT 仍走 upstream 原路径。

---

## 10. 为什么 GPU MTP 不受影响

GPU 路径的第一道隔离是：

```python
current_platform.device_type == "npu"
```

CUDA 时不会调用：

- `_uses_native_npu_mtp_reload()`；
- `_raise_if_native_npu_reload_failed()`；
- vLLM-Ascend prepare hook；
- 新增 native transaction。

单元测试还人为给 worker 设置了一个 NPU-only failure 状态，并把 selector 替换成“一旦调用就失败”的
函数；CUDA 测试仍按原路径完成。这不只是根据代码推断，而是对负向路径做了执行验证。

---

## 11. 为什么 graph/eager 不做两个分支

曾经容易产生的错误思路是：

```text
if graph:
    做特殊 copy-back
else:
    直接 load_weights
```

这会制造两套权重语义，并让 eager 测试掩盖 graph 生命周期问题。本次设计认为：

- 权重更新事务与执行模式无关；
- graph 需要的 storage 保证由 vLLM/vLLM-Ascend lifecycle 提供；
- veRL 只编排相同 target/drafter snapshot；
- graph/eager 在 reload 完成后的 decode 阶段才分开。

测试以 `enforce_eager=False/True` 参数化，要求两种配置产生完全相同的 reload 事件序列。

---

## 12. 单元测试覆盖了什么

本次定向测试文件共 22 个测试通过，其中新增 native NPU MTP 重点覆盖如下：

| 测试 | 防止的回归 |
|---|---|
| graph/eager 生命周期顺序相同 | 防止为 graph 写旁路或漏同步 drafter |
| CUDA MTP 保持原路径 | 防止影响 GPU MTP |
| 非 MTP NPU 保持原路径 | 防止扩大 NPU 行为范围 |
| draft config 在 mutation 前校验 | 防止半初始化后才报配置错 |
| backend prepare hook 在 mutation 前校验 | 防止无配套 vLLM-Ascend 时破坏模型 |
| vLLM public API 在 mutation 前校验 | 防止版本不匹配时进入半更新 |
| native failure 后 fail-stop | 防止混合新旧权重继续运行 |
| selector 排除 QAT/ModelOpt/non-standard | 防止特殊 loader 被错误接管 |
| IPC 复用 buffer 所有权 | 防止后一 bucket 覆盖前一权重引用 |
| target/drafter 分别适配名字 | 防止 `.base_layer` 命名错位 |
| buffers 在两个 finalize 后更新 | 防止 buffer 写入 meta/临时 storage 后丢失 |

本地发布前执行结果：

```text
22 passed
ruff check: passed
ruff format --check: passed
py_compile: passed
git diff --check: passed
```

这些是 CPU 行为和接口测试，不等价于 Atlas A3 真机 graph 精度测试。

---

## 13. 对当前代码的把握和仍需真机确认的边界

### 13.1 把握较大的部分

- 修改建立在已合入 #5599 的新 upstream 上，不再复制它的名字规范化实现；
- NPU-only 分发清楚，CUDA 有负向单测；
- target/drafter 的事件顺序、config、名字和 buffer 时序有单测；
- 缺 API、缺 hook、缺 draft config 都在 mutation 前失败；
- 之前能够长跑的版本已经证明“target/drafter + Ascend storage-stable reload”这个问题方向正确；
- 本次是把该方向收敛到更符合 upstream 模块边界的实现。

### 13.2 仍必须由 A3 实验确认的部分

- 当前 #5599 基线与配套 vLLM/vLLM-Ascend 组合的真实加载；
- graph 和 eager 至少两次连续 actor 更新；
- target/drafter 接受率是否保持合理而非只在第一步正常；
- MTP loss、reward、生成格式与 acceptance 是否分别符合预期；
- 35B-A3B 下 clone 一份接收 tensor 的峰值 host/device 内存和权重同步耗时；
- 长跑中的 sleep/wake、重复 reload 和 graph replay 稳定性。

因此总体判断是：**代码逻辑和路径隔离把握较大，适合进入 A3 验证；是否可以正式合入仍以这轮
graph/eager 连续更新实验为准。** 不应把 CPU UT 表述为“已经完成 NPU 端到端验证”。

---

## 14. 建议的真机验证矩阵

每个模式至少跑两个完整训练 step，最好覆盖 5～10 次 actor-to-rollout 更新。

| 场景 | 必测 | 观察项 |
|---|---|---|
| eager + MTP | 是 | 连续更新、acceptance、reward、MTP loss |
| `FULL_DECODE_ONLY` graph + MTP | 是 | 同上，并确认没有旧 storage 行为 |
| eager + 非 MTP | 建议 | 确认原 NPU 路径未回归 |
| GPU + MTP | upstream CI/条件允许时 | 确认 CUDA 路径完全不进入新函数 |

至少保存：

```bash
git -C /workspace/mtp-trial/verl-mtp rev-parse HEAD
git -C /workspace/mtp-trial/vllm-ascend-mtp rev-parse HEAD
git -C /workspace/mtp-trial/vllm rev-parse HEAD

python3 -m pip show verl vllm vllm-ascend torch torch-npu ray
python3 /workspace/mtp-trial/vllm-ascend-mtp/collect_env.py
npu-smi info
```

验收不要只看“启动成功”，应确认：

- `training/global_step >= 2`；
- 第二次及后续 rollout 均成功；
- `actor/mtp_losses/mtp_1_loss` 是有限值；
- speculative acceptance 不在更新后永久掉到 0；
- 没有 `weight_loader` 属性错误；
- 没有 mixed layout、meta buffer、native reload fail-stop 错误；
- reward 与生成结果格式相符；
- graph/eager 使用完全相同的三个仓库 SHA。

---

## 15. 更新现有试用环境

在 A3 容器的 bash 中：

```bash
cd /workspace/mtp-trial/verl-mtp
git status --short
git checkout main
git pull --ff-only origin main
python3 -m pip install --no-deps -e .
```

然后确认配套后端：

```bash
cd /workspace/mtp-trial/vllm-ascend-mtp
git status --short
git checkout main
git pull --ff-only origin main
python3 -m pip install --no-build-isolation --no-deps -e .
```

如果 `git status --short` 有本地修改，先保存或另建目录，不要直接覆盖。安装后必须停止并重新创建
Ray、veRL 和 vLLM worker；已经 capture ACLGraph 的旧进程不会因为磁盘上的 Python 文件变化而
自动更新。

---

## 16. 常见评审问题与回答

### Q1：为什么不全部改在 vLLM-Ascend？

因为 vLLM-Ascend 不知道 veRL 的 IPC bucket 事务，也不负责判断 actor 的同一份权重何时要同时发给
target 和 drafter。后端只提供 storage/layout capability，事务编排属于 veRL。

### Q2：为什么不全部改在 veRL？

veRL 不应知道 Ascend FusedMoE 的 transpose、NZ layout 或 ACLGraph storage 细节。把这些写进 veRL
会成为直接/间接新增后端模型行为，也难以被其他平台维护。因此后端 prepare 仍由 vLLM-Ascend 提供。

### Q3：为什么不用 #5599 的标准 `reload_weights()`？

该 API 路径只处理 main model。#5599 已明确让 MTP fallback，因为还存在 drafter。直接复用会只更新
target，无法保证 target/drafter 同一快照。

### Q4：为什么不在 graph 分支里修，eager 保持旧逻辑？

问题是权重生命周期和 storage 一致性，不是 decode 开关。两套更新实现会让 graph/eager 语义漂移；
正确方式是两种模式共享 native lifecycle，由后端保证 graph 所需 storage。

### Q5：为什么 parameter 立即加载，buffer 要延后？

layerwise initialize/finalize 管理 parameter 重建；registered buffer 在 initialize 期间可能临时变成
meta tensor。延后到 finalize 后重新获取 live buffer，才能保证 `copy_` 写入最终 storage。

### Q6：为什么 clone 一次，而不是 target/drafter 各 clone 一次？

必须脱离 receiver 的复用 buffer，所以至少 clone 一次；但 checkpoint source 按 vLLM loader 契约是
只读输入，两个模型分别从同一 owned snapshot 拷贝即可。再 clone 一整份会增加大模型峰值内存。
特殊量化 loader 已排除，不在此假设范围内。

### Q7：为什么 native reload 失败后不 fallback？

mutation 发生后无法证明所有层、两个模型和 buffers 都仍属于同一版本。fallback 可能把可见错误变成
静默精度问题，所以要求重建 worker。

### Q8：为什么每次 reload 前还要 patch `weight_loader`？

初始化时 patch 过不代表经过 sleep/wake、Parameter view 或 post-load 转换后属性仍在。在线更新点
重新 patch 是幂等兼容动作，并且同时覆盖 target 和 drafter。

### Q9：这会影响 GPU MTP 吗？

不会进入新路径。代码有 `device_type == "npu"` 硬守卫，CUDA 负向单测验证 selector 和 fail-stop
状态均不会被访问。

### Q10：支持 FP8、QAT 或 dynamic EPLB 吗？

本路径明确排除 FP8/QAT/ModelOpt QAT；配套 vLLM-Ascend 对 dynamic EPLB 也不作本次支持声明。
不能因为 BF16 35B-A3B 通过就外推到这些组合。

### Q11：为什么 target 和 drafter finalize 不能共用同一个 config？

两者是不同 runtime model。draft model config 来自 `speculative_config.draft_model_config`，缺失就应在
mutation 前失败，而不是拿 target config 猜测。

### Q12：这次是否新增模型或 monkey-patch vLLM-Ascend 模型类？

没有。veRL 只使用现有 model runner、drafter 对象和 vLLM 公共 reload API；Ascend 专属能力通过后端
worker capability 暴露，没有在 veRL 新增模型实现。

### Q13：为什么代码里没有 `is_qwen3_5` 或 hidden-size 魔数？

分发依据是平台、speculative method、实际 drafter 和 loader 类型，而不是模型名字或 shape。这样既
避免把模型白名单写进 model runner，也能让不支持的后端在 capability 校验处明确失败。

### Q14：接受率恢复是否等于 reward 一定恢复？

不等于。接受率说明 speculative candidate 与 target 的匹配程度；reward 由任务答案和 reward
function 决定。实验必须分别记录二者。

---

## 17. VS Code 中最直观的检视方法

先定位核心提交：

```bash
git show --stat cbb9afe1
git diff a07d3e32..cbb9afe1 --name-status
```

查看生产代码：

```bash
git diff a07d3e32..cbb9afe1 -- \
  verl/workers/rollout/vllm_rollout/utils.py
```

查看测试：

```bash
git diff a07d3e32..cbb9afe1 -- \
  tests/workers/rollout/test_vllm_weight_update_utils_on_cpu.py
```

建议检视顺序：

1. 先看 `update_weights_from_ipc()` 新增的 NPU-only 入口；
2. 再看 `_update_weights_from_ipc_with_native_npu_reload()` 的事务顺序；
3. 再看 `_load_weights_with_native_layerwise()` 的名字、clone 和 buffer 分流；
4. 最后逐个对照测试中的事件序列和负向路径。

不要从 346 行测试 helper 开始读，否则容易把 fake vLLM 模块误认为生产实现。

---

## 18. 最终判断标准

如果实验满足以下条件，这一版才可以从“代码上合理”推进到“有真机证据支持合入”：

1. 同一组 veRL/vLLM/vLLM-Ascend SHA；
2. eager 与 graph 各自连续完成多次 actor 权重更新；
3. target/drafter acceptance 更新后不永久归零；
4. MTP loss 有限，reward/生成格式符合任务预期；
5. 没有 loader、mixed layout、meta buffer 或 fail-stop 异常；
6. GPU/非 MTP 回归由 upstream CI 或补充环境验证；
7. 保存峰值内存、权重同步时延与实际生成吞吐数据。

这份代码的目标是把最危险的隐式行为变成明确、可校验的生命周期：先验证 capability，再同时准备
target/drafter，加载同一份 owned snapshot，分别 finalize，最后写 buffers；任何半更新异常都停止
worker。它解决的是 MTP 在线权重快照一致性，不是通过修改 reward 或 speculative 算法来掩盖现象。
