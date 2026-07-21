# Qwen3.5-35B-A3B MTP Ascend 试用指南

> 本仓库是跨部门联调使用的公开试用快照，不是 veRL 官方发布版本，也不是待上游合入的最终 PR 形态。
> 请始终与 [Mengyuyang/vllm-ascend-mtp](https://github.com/Mengyuyang/vllm-ascend-mtp)
> 的 `main` 配套使用，不要只替换其中一个仓库。

## 1. 这份试用代码解决什么

当前快照用于验证：

- Qwen3.5-35B-A3B；
- Ascend Atlas A3，单节点 16 NPU；
- Megatron/MindSpeed actor 与 vLLM-Ascend rollout；
- MTP training 与 MTP speculative rollout 同时开启；
- eager 和 `FULL_DECODE_ONLY` ACLGraph 两种模式；
- actor 更新后，rollout target 与 MTP drafter 使用同一份新权重；
- request-level speculative acceptance 指标传到 veRL trainer。

本仓库没有新增 Qwen3.5 模型实现，也没有修改 reward function。模型结构和 Qwen3.5
Megatron/MindSpeed Bridge 能力仍由基础训练环境提供。

## 2. 代码身份

| 组件 | 本次公开试用身份 |
|---|---|
| `Mengyuyang/verl-mtp` | `main` |
| veRL upstream 基线 | `a07d3e32d2b40ec35e9514ebebd7361db4d6f554` |
| veRL NPU MTP 核心修复 | `cbb9afe1fd5606ae414661286dbc68d7dfd51608` |
| veRL PR #5599 合入提交 | `a32d63538a765577f73b7f420c28cb0fe89f650e` |
| `Mengyuyang/vllm-ascend-mtp` | `main` |
| vLLM-Ascend 核心代码冻结来源 | `728a937384dee263ce1d914757e637983e14fbe5` |
| vLLM-Ascend 当前声明的 vLLM main-verified 提交 | `1f486d96a17303ce8db8e02be39545b2be338446` |
| veRL 包版本 | `0.9.0.dev` |

公开仓库 `main` 还包含兼容旧试用历史的整合提交和说明文档，因此 `main` HEAD 会晚于表中的
“核心修复”。需要检视本次运行逻辑时，请比较 `a07d3e32..cbb9afe1`，不要把公开仓库的
历史整合提交误认为正式 PR diff。详细方法见
[NPU MTP native reload 详细代码走读](MTP_NATIVE_NPU_RELOAD_CODE_WALKTHROUGH_ZH.md)。

## 3. 环境版本口径

以下三类信息不要混为一谈。

### 3.1 已确认的试用范围

- 模型：Qwen3.5-35B-A3B；
- 硬件：Atlas A3，单节点 16 NPU；
- 数据类型：BF16、未量化 FusedMoE；
- rollout PP：1；
- eager/graph：用户已确认两个冻结代码版本均可运行。

### 3.2 当前源码声明的依赖

| 组件 | 版本 |
|---|---|
| Python | 推荐 3.11；仓库要求 `>=3.10` |
| CANN | `9.0.0` |
| PyTorch | `2.10.0` |
| torch-npu | `2.10.0` |
| transformers | `5.5.4` |
| triton-ascend | `3.2.1` |
| vLLM main-verified | `1f486d96a17303ce8db8e02be39545b2be338446` |

`1f486d96...` 是当前 vLLM-Ascend 仓库声明的配套 API 基线，不应简写成普通
`vLLM v0.23.0`。

### 3.3 尚未保存为最终实验清单的版本

本地没有最终 graph/eager 试验机器的完整 `pip freeze`、镜像 digest、driver、firmware、
ATB、HCCL 和 MindSpeed-Bridge SHA。因此这些值不在这里虚构。

推荐试用方优先复用已经能够运行 Qwen3.5 Megatron/MindSpeed 的 A3 基础容器，再覆盖安装
下面两个源码仓库。不要直接执行本仓库旧的 `scripts/install_vllm_mcore_npu.sh`，该脚本仍可能
安装旧的 vLLM/vLLM-Ascend release 组合。

## 4. 安装

以下命令在 A3 容器的 bash 中执行。

### 4.1 安装配套 vLLM core

```bash
mkdir -p /workspace/mtp-trial
cd /workspace/mtp-trial

git init vllm
git -C vllm remote add origin https://github.com/vllm-project/vllm.git
git -C vllm fetch --depth 1 origin 1f486d96a17303ce8db8e02be39545b2be338446
git -C vllm checkout FETCH_HEAD

cd vllm
VLLM_TARGET_DEVICE=empty python3 -m pip install -e .
cd ..
```

### 4.2 安装本次 vLLM-Ascend

```bash
git clone --recurse-submodules https://github.com/Mengyuyang/vllm-ascend-mtp.git
cd vllm-ascend-mtp
python3 -m pip install --no-build-isolation --no-deps -e .
cd ..
```

### 4.3 安装本次 veRL

```bash
git clone --recurse-submodules https://github.com/Mengyuyang/verl-mtp.git
cd verl-mtp
python3 -m pip install --no-deps -e .
cd ..
```

这里使用 `--no-deps`，是为了避免覆盖基础容器中已经匹配的 torch、torch-npu、
Megatron 和 MindSpeed。若基础环境尚不完整，应先按 veRL Ascend 官方文档准备训练环境，
再执行上述源码覆盖。

安装后必须重新创建 Ray、veRL 和 vLLM worker，不能只把 Python 文件复制进已经捕获
ACLGraph 的旧进程。

## 5. 安装身份检查

```bash
git -C /workspace/mtp-trial/vllm rev-parse HEAD
git -C /workspace/mtp-trial/vllm-ascend-mtp rev-parse HEAD
git -C /workspace/mtp-trial/verl-mtp rev-parse HEAD

python3 -c "import torch, torch_npu, vllm, vllm_ascend, verl; print('torch', torch.__version__); print('torch_npu', torch_npu.__version__); print('vllm', vllm.__version__); print('vllm_path', vllm.__file__); print('vllm_ascend_path', vllm_ascend.__file__); print('verl_path', verl.__file__)"

python3 /workspace/mtp-trial/vllm-ascend-mtp/collect_env.py
python3 -m pip show torch torch-npu vllm vllm-ascend verl transformers triton-ascend ray
npu-smi info
```

请把这些输出和训练日志一起保存，避免后续无法确认实际加载的是哪个仓库。

## 6. 最小 MTP 配置

在原有、已经能运行 Qwen3.5-35B-A3B 的 veRL 启动命令中加入或确认：

```bash
export VLLM_USE_V1=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
```

```bash
actor_rollout_ref.model.mtp.enable=True \
actor_rollout_ref.model.mtp.enable_train=True \
actor_rollout_ref.model.mtp.enable_rollout=True \
actor_rollout_ref.model.mtp.detach_encoder=True \
actor_rollout_ref.model.mtp.mtp_loss_scaling_factor=0.1 \
++actor_rollout_ref.model.mtp.method=mtp \
++actor_rollout_ref.model.mtp.num_speculative_tokens=5 \
actor_rollout_ref.rollout.name=vllm \
actor_rollout_ref.rollout.load_format=dummy \
actor_rollout_ref.rollout.dtype=bfloat16 \
actor_rollout_ref.rollout.disable_log_stats=False \
actor_rollout_ref.rollout.calculate_log_probs=True \
++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
```

`+` 或 `++` 前缀取决于该字段是否已存在于你的 Hydra schema；不要机械复制前缀。
数据路径、模型路径、Megatron 并行度和 reward 配置继续使用试用方自己的已验证设置。
`load_format=dummy` 表示 rollout 先按结构初始化，再由 veRL 在线同步 actor 权重，不表示
后续一直使用随机权重。

### eager 模式

```bash
actor_rollout_ref.rollout.enforce_eager=True
```

### ACLGraph 模式

```bash
actor_rollout_ref.rollout.enforce_eager=False \
++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
```

graph 与 eager 使用相同的 MTP 权重更新实现。不要通过 graph 开关切换到另一套手工
`load_weights()` 逻辑。

## 7. 最小验收

不能只验证“进程启动成功”，至少运行两个完整训练 step。

应确认：

- `training/global_step >= 2`；
- `actor/mtp_losses/mtp_1_loss` 为有限值；
- actor update 后第二次 rollout 仍能完成；
- 没有 `function object has no attribute weight_loader`；
- 没有 `Parameter object has no attribute weight_loader`；
- 没有 mixed layout、native reload poisoned 等错误；
- 可用时能看到 `rollout/spec_accept_rate` 和 `rollout/spec_accept_length`；
- graph/eager 分别保存完整版本和运行日志。

`reward` 和 speculative acceptance 是不同指标。reward 为 0 还可能来自数据、输出格式和
reward function，不能单独用于判断 MTP 权重同步是否成功。

## 8. 当前边界

本试用快照当前只声明：

- Qwen3.5-35B-A3B；
- BF16、未量化 FusedMoE；
- Atlas A3；
- target 与本地 MTP drafter；
- rollout PP=1；
- eager 或 `FULL_DECODE_ONLY`；
- 标准在线权重更新。

暂不声明支持：

- W8A8、W4A8、FP8、QAT 等量化 MTP；
- dynamic EPLB；
- vLLM rollout PP>1 的全部 rank；
- 任意 vLLM main 提交；
- 其他模型仅因 shape 相似即可直接复用；
- 生产级性能、精度或稳定性 SLA。

若 native reload 在 mutation 开始后失败，必须销毁并重建 rollout worker，不能在同一个
worker 上静默 fallback 或重试。

## 9. 反馈问题时请附带

- 三个 Git SHA：veRL、vLLM-Ascend、vLLM；
- `collect_env.py`、`pip show` 和 `npu-smi info` 输出；
- graph/eager 模式和 TP/PP/CP/EP/rollout TP；
- MTP 配置；
- 从 engine config 到异常位置的完整日志；
- 至少两个 step 的 MTP loss、update_weights、reward 和 acceptance 指标。

Megatron-Bridge 兼容内容现在由包含 veRL PR #5599 的 upstream 基线提供，不再把早期 6695
回补作为一组独立运行补丁叠加。旧回补提交仅作为公开仓库可快进更新的历史祖先保留；正式
检视本次 NPU MTP reload 修复时只看 `a07d3e32..cbb9afe1`。
