# 原生 NCM benchmark 执行计划

更新日期：2026-12-01。分支：`native-ncm-benchmark`。

目标：在现有 RTX 4060 8GB Windows 机器上，建立官方 NCM eager 推理的可复现基线，回答生成质量、延迟、吞吐、显存和阶段开销分别如何。

当前阶段：benchmark 工具已搭建，按工作部分逐次 commit。三个任务的真实权重已通过本机 CPU 一致性检查；Windows 4060 的正式质量、性能与显存实验尚未执行。运行入口见 [使用说明](benchmarks/NATIVE.md)，实施与验证证据见 [交付报告](reports/results/F12-v1.md)。未勾选项仍待实测。

## 1. 已确定的范围

- [x] 创建独立分支 `native-ncm-benchmark`，基于本地 `main`。
- [x] 确定使用官方 eager 路径，关闭编译、CUDA Graphs 和 KV cache。
- [x] 确定正式硬件为现有 RTX 4060 8GB Windows；当前 Mac 用于准备与分析。
- [x] 完成初步源码、数据发布和本地资产核验，保存 F12 v1 提案。
- [x] 实施三任务的推理 benchmark 工具、配置、评分器和报告入口。
- [ ] 在 Windows 4060 上完成三任务的正式推理基线。

第一版直接使用官方预训练的 generator 与 concept tokenizer/decoder，不训练新模型，也不需要下载训练集。保持官方架构、权重、level schedule、输出长度和任务生成策略。

基线配置：FP32，关闭 autocast、TF32、`compile`、`resize_matmul`、`cuda_graphs`、`kv_cache`，使用官方 Python reference token picker。主表 CFG=0；WMT14 另测 CFG=1。

WMT14/XSum 保留固定官方版本的 `soft_decisions=true`；LM1B-small 保留对应的采样与 penalties。soft decisions 属于生成策略，不属于执行优化。BF16、训练、在线 serving、多 GPU 和系统优化作为后续独立工作。

## 2. 需要准备什么

| 项目 | 需要的内容 | 当前情况与下一步 |
| --- | --- | --- |
| 官方源码 | `HazyResearch/ncm@af2cf6f63d4b4a1f8b0906a16388d6753f240992` | 已新增固定版本子模块 `upstream/ncm-native`，保留历史 fork |
| 运行环境 | Python 3.11、CUDA PyTorch、任务依赖与评分工具 | Windows Setup/Preflight 已实现；PyTorch 2.6.0/cu118 在 4060 上的兼容性仍待验证 |
| WMT14 | generator、codec、Qwen tokenizer、德语输入和英文参考译文 | 本地齐全、hash 通过；3003 条 inputs/refs 通过加载检查 |
| XSum | 对应 generator、codec、GPT-2 tokenizer、文章输入和参考摘要 | 本地齐全、hash 通过；11334 条 inputs/refs 通过加载检查 |
| LM1B-small | small generator、共享 codec、BERT tokenizer | 本地齐全、hash 通过；未下载训练语料 |
| 质量评分 | sacreBLEU、ROUGE、GPT-2-large scorer | 入口与固定资产齐全；生成与评分采用独立进程 |
| 结果目录 | 配置、原始数据、完整输出、环境记录、报告和图表 | 已实现独立目录、产物校验、失败矩阵和资源账本 |

已固定 checkpoint revision：`171e156fdf51d73e5013087e8eb45eb68c31fd39`；dataset revision：`03000aa19966439de99c85a58c8e3d2f895a70ee`。输入 tokenizer 与 scorer 的 revision 已在 `benchmarks/native_assets.py` 锁定。

源码 eval 配置与随权重发布的配置分别存档，显式记录差异。下载只取实际需要的文件，已有资产核对 hash 后复用。

## 3. 执行步骤

### 阶段 A：确认环境和资产

- [ ] 采集 Windows 主机的 GPU、可用显存、驱动、WDDM、CPU、RAM、磁盘和软件版本。
- [ ] 建立隔离环境，确认 CUDA 可用；先测试官方代码与依赖兼容性，再冻结锁文件。
- [x] 准备固定 SHA 的官方源码，验证实际 Python import 来源。
- [x] 核对本机 WMT14 权重、tokenizer、sources 和 references 的版本、hash 与数量。
- [x] 实现 manifest，保存完整生成配置、优化开关、CPU 线程和 attention backend 设置。

完成条件：来源明确、资产齐全、环境能加载模型，具备运行单批 WMT14 的条件。

### 阶段 B：搭建最小测量入口

- [x] 复用现有 `benchmarks/core.py` 的统计和 provenance 逻辑，新增明确命名的 native 入口。
- [x] 分开组织输入准备、官方生成调用、输出解码和质量评分。
- [x] 检查所有速度开关及实际 callable；显式使用 reference picker，避免官方入口自动启用融合 kernel。
- [x] 沿用生成时的最终 latent；soft decisions 路径不能改成从离散 codes 重新构造 latent。
- [x] 实现逐 batch 延迟、窗口吞吐、实际输出 token 数、显存峰值、输出 hash 和失败记录。
- [x] 用可手算的小记录验证样本计数、吞吐、EOS/PAD 处理和失败统计。

已实现 `benchmarks/native.py` 驱动，`native_assets/runtime/profile/metrics/report.py` 支撑模块、三个任务配置、debug tests，以及 `scripts/native-benchmark.ps1`。

完成条件：同一官方生成调用可用于 correctness、quality、E2E 和独立 profile，各模式的计时边界清楚。

### 阶段 C：跑通 WMT14 小规模验证

本机 CPU 已完成 3 样本、B=2（含尾批）、CFG=0/1 的真实权重检查：final IDs/codes 完全一致，latent 最大差为 0，RNG 一致，profile 不改变输出。下列 32 样本与容量验收仍需在 Windows/CUDA 上执行。

- [ ] 先运行 32 条样本，覆盖短 prompt、padding 和不足整批的尾批。
- [ ] 与直接调用固定官方 reference 比较；同精度、同 batch、同 RNG 状态下 final IDs 精确一致。
- [ ] 验证 soft latent 的数值、最后一个 level、NaN/Inf 和重复执行状态。
- [ ] 探测 B=1/2/4/8 的显存边界；保存 OOM，不在原实验标签下偷偷缩小 batch。
- [ ] 对比 profile 开关前后的输出，确认插桩不改变结果。
- [ ] 用实际吞吐估算完整矩阵的运行时间，更新资源账本。

完成条件：正确性和路径检查通过，明确哪些 batch 能运行，剩余工作在预算内。

### 阶段 D：完成 WMT14 正式基线

- [ ] 对全 3003 条测试样本评分，报告 BLEU、chrF、长度比与覆盖率。
- [ ] 对可运行的 B=1/2/4/8 测 E2E；CFG=0 和 CFG=1 分开记录。
- [ ] 每个配置固定 1024 条性能样本，稳定 warmup 后测量 5 个窗口。
- [ ] 在 B=1 和 B=4（若可运行）单独做阶段 profile。
- [ ] 输出第一份质量、速度、显存和阶段耗时报告，并汇总实际资源消耗。

完成条件：每个已发布数据点有原始记录、配置和复现命令；失败与未完成项有明确标记。

### 阶段 E：扩展到 XSum 和 LM1B-small

- [x] 分别接入各任务的官方模型、输入处理、采样和 token selection；CPU 真实权重检查通过。
- [ ] 各做一次 32 样本验证及显存探测，通过后再运行正式矩阵。
- [ ] XSum 对全 11334 条测试样本评分，保留完整参考摘要，报告 ROUGE-1/2/L。
- [ ] LM1B-small 按 seeds `[42,0,1,2,3]` 各生成 256 条，报告 generative PPL 和 unigram entropy。
- [x] 实现 LM1B 先保存生成结果、退出 NCM 进程，再加载 GPT-2-large 评分。
- [ ] 沿用相同测量协议，完成各任务的吞吐、延迟、显存和 profile。

完成条件：三个任务使用各自正确的生成/评分协议，结果可以按同一测量口径展示。

### 阶段 F：整理交付物

报告生成器已实现以下格式；正式 GPU 图表与完整质量表需要阶段 D/E 的真实数据。

- [ ] 延迟与吞吐随 batch 变化的图表。
- [ ] 显存随 batch 变化的图表与 OOM/未完成矩阵。
- [ ] prompt、各 concept level、decoder、token selection 等阶段的耗时分解。
- [ ] 完整任务质量表与生成配置说明。
- [x] 实现原始输出、样本索引、seed、hash、环境 manifest、PowerShell 复现命令和资源账本。
- [x] 写入 `reports/results/F12-v1.md`，区分本机工具验证与待执行的 Windows 4060 实验。

## 4. 固定评测矩阵

| 任务 | 完整质量评估 | 性能输入 | Batch | 生成配置 |
| --- | --- | --- | --- | --- |
| WMT14 | 3003 条；BLEU、chrF、长度比 | 官方顺序前 1024 条 | 1/2/4/8 | FP32，CFG=0；CFG=1 单列 |
| XSum | 11334 条；ROUGE-1/2/L | 官方顺序前 1024 条 | 1/2/4/8 | FP32，CFG=0 |
| LM1B-small | 5 seeds × 256 条；Gen. PPL、entropy | 每窗口生成 1024 条 | 1/2/4/8 | FP32，官方采样参数 |

质量评估样本量以数据加载后的覆盖检查为准，发现差异先调查。性能子集固定索引并记录长度分布，不将其说成完整测试集的质量评估。

每个可运行配置至少 5 个测量窗口。warmup 最少 10 批，直到相邻两个 5-batch 中位数差异不超过 5%，最多 50 批；未稳定的配置单独标记。profile 使用 5 个窗口、每窗 16 个完整 batch，独立于正式 E2E。

## 5. 统一测量与验收规则

- 主 E2E：CPU 任务输入准备 → H2D → 全部 concept levels 与最终 latent → decoder/token selection → D2H → 最终文本。XSum 的发布输入已经 tokenized，要明确这一边界。
- 另列 CPU token IDs → CPU final IDs 的诊断结果；不能与包含文本处理的 E2E 混用。
- 使用覆盖完整 CUDA 工作的同步墙钟；profile 的 CUDA event span 与 CPU enqueue 分列，不把 event span 直接当成纯 kernel 时间。
- loading、warmup、评分和结果写盘不计入 steady-state；冷启动若测量则单列。
- 主指标：最终输出延迟 p50/p95、完成 sequences/s、实际输出 tokens/s、峰值 allocated/reserved 与增量显存。
- 文本 token、输出槽位与 concept code 数分别统计；吞吐按实际完成数计算，整批时间除以 B 不能冒充请求延迟。
- 每个配置使用独立进程；不让评分模型或其他任务的缓存污染显存测量。
- 不过滤长 reference，不截短参考答案来适配模型输出；测试集不参与调参。
- 任何正确性失败、缺失输出、来源不明或意外开启优化的配置，都不发布为有效性能结果。
- 保留 OOM、负面结果和预算内未完成项；不以缩短输出、改变精度或减少正式样本掩盖失败。

## 6. 资源安排

| 资源 | 初始规划 |
| --- | --- |
| GPU | 现有 RTX 4060 8GB，单卡，按任务串行运行 |
| NCM 权重 | 三任务合计约 2.77 GB；能核验的现有文件复用 |
| 模型与数据新增下载 | 建议上限 8 GiB，包含评分器；软件包另预留 4 GiB |
| 可用磁盘 | 建议至少预留 25 GiB，获取资产前按文件清单复核 |
| WMT14 首阶段 | 建议最多 2 GPU 小时，用小规模试跑校正估算 |
| 三任务总量 | 暂按最多 8 GPU 小时规划，包含加载、验证、warmup、profile 和评分；不保证足够 |

GPU 时间为后续实测规划，目前 GPU 消耗为 0。本次用户授权已覆盖工具搭建及必要本机验证；已核验的 32 项模型、数据与 tokenizer/scorer 资产总计 6,058,522,560 bytes（含复用文件），低于工具的 8 GiB 上限。正式实验按总预算累计，8GB 下的大 batch 是否可运行由实测决定。

## 7. 后续训练 benchmark

推理基线完成后，如需测训练，再单独制定训练计划：先 TinyStories train/valid，再 LM1B train/valid。

- Stage 1：训练 concept tokenizer，测 step time、文本 tokens/s、显存、重建质量和 codebook utilization。
- Stage 2：冻结 tokenizer 训练 generator，测 forward/backward/optimizer 成本和生成质量随 GPU-hours 的变化。
- 分别报告两阶段及合计成本，计入在线编码或离线 codes 预计算；只训练 generator 必须标为 Stage-2-only。
- 先补齐 trainer、数据处理、恢复训练与配方，再用短 pilot 判断 4060 上的可行性和预算。

下一步是 **在 Windows 4060 上运行 Setup → Preflight → Check**，完成 WMT14 的 32 样本正确性与显存验证，再按实测成本分配正式质量/E2E/profile 预算。复现命令见 [使用说明](benchmarks/NATIVE.md)。
