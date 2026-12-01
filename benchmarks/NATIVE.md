# 原生 NCM benchmark 使用说明

本入口使用 `HazyResearch/ncm@af2cf6f63d4b4a1f8b0906a16388d6753f240992` 的官方模型，在 FP32 eager 下测量 WMT14、XSum、LM1B-small。计划见 [plan.md](../plan.md)，实施与验证记录见 [F12 交付报告](../reports/results/F12-v1.md)。

关闭 compile、resize matmul、CUDA Graphs、KV cache；显式使用官方 Python reference token picker。WMT14/XSum 保留官方 soft decisions。代码直接使用生成时返回的最终 latent，不以离散 codes 重建来替代 soft latent。旧 WMT14 benchmark 继续保留自己的入口与历史协议。

## 在 Windows RTX 4060 上准备

在仓库根目录的 PowerShell 中执行。`Setup` 建立 `.venv-native`，初始化官方子模块、安装固定直接依赖、下载并验证选定的公开资产；不会启动正式跑分。

```powershell
git fetch origin
git switch native-ncm-benchmark
.\scripts\native-benchmark.ps1 -Phase Setup -Tasks wmt14
.\scripts\native-benchmark.ps1 -Phase Preflight -Tasks wmt14
.\scripts\native-benchmark.ps1 -Phase Check -Tasks wmt14 -BudgetSeconds 1800
```

运行脚本需要本机已有 Python 3.11、Git 和可用的 NVIDIA 驱动。默认沿用计划中的 PyTorch 2.6.0/cu118；`Preflight` 会记录实际环境并检查 CUDA 和资产。不要把工具搭建完成当成 Windows/CUDA 已经通过验证。

补齐另外两个任务时：

```powershell
.\scripts\native-benchmark.ps1 -Phase Setup -Tasks xsum,lm1b-small -WithScorer
.\scripts\native-benchmark.ps1 -Phase Check -Tasks xsum,lm1b-small -BudgetSeconds 1800
```

三个任务的输入 tokenizer 只下载 tokenizer 文件。GPT-2-large scorer 只在 `-WithScorer` 时准备，使用单一 safetensors 格式。已有 WMT14 文件逐个与固定 HF revision 的 LFS/Git object hash 比较，发现不同文件时保留文件并报错，不直接覆盖。锁文件在 `artifacts/native/assets.lock.json`，原始 HF 下载缓存在 `.cache/native-hf/`。

## 正式实验

先完成 WMT14。每条命令的预算包含其全部子进程墙钟；多条命令之间需用资源账本累计，不能把每条命令的上限当作同一次批准可重复使用的额度。下面的数字只是分配示例，运行前根据 `Check` 实际成本分配总预算。

```powershell
.\scripts\native-benchmark.ps1 -Phase Quality -Tasks wmt14 -BudgetSeconds 1800 -Output reports/raw/native/wmt14-quality
.\scripts\native-benchmark.ps1 -Phase E2E -Tasks wmt14 -BudgetSeconds 3600 -Output reports/raw/native/wmt14-e2e
.\scripts\native-benchmark.ps1 -Phase Profile -Tasks wmt14 -BudgetSeconds 1200 -Output reports/raw/native/wmt14-profile
.\scripts\native-benchmark.ps1 -Phase Report -InputRuns reports/raw/native/wmt14-quality,reports/raw/native/wmt14-e2e,reports/raw/native/wmt14-profile -Output reports/figures/native/wmt14
```

输出目录必须不存在。默认每个任务读取 `benchmarks/configs/native/<task>.json`：E2E 为 B=1/2/4/8、1024 samples、5 窗口；WMT14 CFG=0/1，其他任务 CFG=0。完整质量默认使用 WMT14/XSum B=4、LM1B B=8。需要验证其他 batch 的完整质量时，使用 Python CLI 指定 `--batch-sizes`。

每个 batch/CFG 配置在独立进程执行。OOM 会保留失败记录，并跳过同 CFG 下尚未运行的更大 batch；其他配置仍可继续。仅存在 OOM/容量跳过时，命令返回成功表示容量扫描完成，并不表示所有配置均通过；检查 `matrix.json` 的每个状态。其他错误或预算耗尽返回非零。

## Python CLI

需要更细地控制阶段时，直接使用同一驱动。以下 PowerShell 示例均使用 Windows 环境解释器。

```powershell
$python = '.\.venv-native\Scripts\python.exe'

# 只显示资产清单，不联网下载。
& $python -m benchmarks.native prepare --tasks wmt14,xsum,lm1b-small

# 只解析配置，不加载模型。
& $python -m benchmarks.native e2e --task xsum --dry-run

# 小规模正确性检查，包含尾批。
& $python -m benchmarks.native check --task wmt14 --samples 33 --batch-sizes 1,2,4,8 --output reports/raw/native/check-33

# 全量质量生成；LM1B 默认五个 seed，每 seed 256 个样本。
& $python -m benchmarks.native quality --task lm1b-small --output reports/raw/native/lm1b-quality

# 独立进程评分，避免 scorer 与 NCM 同时占用 GPU。
& $python -m benchmarks.native score --input reports/raw/native/lm1b-quality/cfg0-b8 --output reports/raw/native/lm1b-quality/score --budget-seconds 1800

# 显式选择 profile batch；不把它作为无插桩吞吐。
& $python -m benchmarks.native profile --task wmt14 --batch-sizes 1,4 --output reports/raw/native/profile-b1-b4

# 条件任务的 CPU token IDs -> CPU final IDs 诊断口径。
& $python -m benchmarks.native e2e --task wmt14 --boundary ids --output reports/raw/native/ids-e2e

# 某个 batch 输出随形状变化时，补做该 batch 的完整质量。
& $python -m benchmarks.native quality --task wmt14 --batch-sizes 1,2 --output reports/raw/native/quality-other-batches
```

`--samples` 缩小质量样本集时，结果会明确标记 `full_quality_protocol=false`。完整数据集与五 seed 质量协议不能由 smoke 替代。LM1B 的初始 codes 抽样与生成 RNG 交错，因此目前只支持其完整 text 计时口径。

`score --input` 接收具体的 `cfg*-b*` 质量生成目录，而非上层矩阵目录。PowerShell `Quality` 阶段会为所有成功的生成单元调用独立 scorer。

## 测量和正确性约束

- 计时前对所选性能样本逐批调用官方 `Generator._generate` 做 reference parity，包括 codes、final IDs、latent 和 CPU/CUDA RNG 消耗；quality 模式先验证最多 32 条，再生成完整评测集。
- WMT14/XSum 的原始参考文本保持完整；XSum 的官方输入已是 tokenized rows，记录中会说明这一点。
- E2E 覆盖 CPU 输入准备、H2D、所有 levels/latent、decoder、完整 penalties、D2H 和文本解码。`ids` 口径单列。
- 每窗先对实际 batch 形状 warmup 10–50 次，相邻两个 5-batch 中位数差异 ≤5% 才纳入正式结果；不足 5 窗、E2E 样本量不等于 1024 或 profile 每窗批数不等于 16 时，标为 exploratory。
- 墙钟在声明的批/窗口边界同步。哈希、token 计数、评分和文件写入位于正式计时以外。
- 逐 batch 完成延迟不除以 batch size；文本 token、固定输出槽位与 concept code 数分开解释。这里不测在线排队、网络或 serving p99。
- Profile 独立运行。每个 span 保留父级索引；CUDA event span 包含 stream gaps，不能当成纯 kernel time，也不能把父子 span 相加。
- LM1B 有 12 个 hierarchy levels，但官方 level-0 unigram 可以直接提供初始 codes。实际 transformer forward 数由插桩记录，不预设等于 level 数。
- 评分器不随生成进程加载。LM1B 保留 pinned upstream FLM 的 raw-ID decode、128 GPT-2-token 截断和 first-EOS 评分规则；XSum 主质量只计算 ROUGE。

报告会标记是否在同任务、CFG、batch、生成策略、源码/资产和软硬件环境下完成了全量评分。未匹配的配置显示 `NOT_SCORED_AT_THIS_BATCH`。硬件、驱动和依赖变化会分开比较；空闲磁盘、实时温度等波动不参与环境身份匹配。报告不把这种缺失隐藏成“质量已通过”。

## 输出文件

```text
<run>/
  config.json, plan.json, matrix.json
  cfg0-b4/
    command.json, console.log
    manifest.json          # 来源、hash、环境、配置、边界
    correctness.json       # 与官方 reference 的一致性
    warmup.json            # 每窗、每实际形状的 warmup
    batches-*.json         # 逐 batch 延迟、完成数、输出 hash
    windows.json           # 吞吐、延迟统计、显存
    samples.jsonl          # 第一计时窗输出，或全部质量输出
    profile.json           # 仅 profile 模式
    run.json               # 状态、统计、产物 hash
    score/quality.json     # 若运行独立评分
```

报告生成 `report.md`、`summary.json`、`cells.csv`、`profile.csv`、`matrices.json`、`ledger.json`、可用的实测图表和 `figure_manifest.json`。只有真实 CUDA E2E、完整规模且至少五窗、来源有效且成功的记录会进入性能曲线；没有数据时不会生成虚构图。CPU integration 输出不进入 GPU 性能曲线。

质量表会明确区分 `FULL_PROTOCOL` 和 `PARTIAL_DIAGNOSTIC`；评分原始输出变更时，报告拒绝继续。资源账本累计输入目录中的 matrix 与独立 scorer 墙钟（包含加载和正确性 gate），不会把它称为 GPU kernel 时间，也不包含 setup/preflight 或未传入的运行目录。

## 本机测试与已知边界

```bash
python -m pytest tests/debug/test_native.py -q
python -m benchmarks.native check --device cpu --samples 3 --batch-sizes 2 --cfg-scales 0,1 --output reports/raw/native/cpu-check
```

CPU `check` 只做诊断。官方 CUDA 构造函数硬编码 `.cuda()`，CPU 诊断加载器复用官方模型类与 `Generator` 方法，仅显式改为 CPU 初始化；CUDA 路径仍使用官方构造函数。无 CUDA 时，`e2e` 和 `profile` 明确拒绝运行。

单元测试使用小尺寸的真实官方 transformer、quantizer 和 decoder，覆盖三类任务的生成分支、soft latent、penalties、RNG、尾批、插桩恢复，以及手算统计、评分覆盖、来源冲突、OOM 和超时处理。实际 checkpoints 的本机集成验证与尚未运行的 Windows/CUDA 验证分别列在交付报告中。
