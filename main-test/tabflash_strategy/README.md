# TabFlash 全角色策略实验：v20 / v22

冻结来源为 `ep_strategy/prepared/continuous/v20` 与 `v22` 的运行代码和提示词，文件哈希见 `frozen_sources.json`。源快照不改动；运行时配置将全部五个角色（理解、选择、求解、检查、策略规划/维护）换成同一 TabFlash 4B 合并权重，不调用 GLM/API，不继承旧模型的策略库。两版各自从空库开始。

默认 v20 使用物理 GPU **0,1**，v22 使用 **2,3**。每张 GPU 放一个完整模型副本，不是张量并行。每版只有一个协调进程：同一学习批次的 10 条样本共享冻结策略快照，两个模型副本领取请求；批次完成后按原顺序提交策略更新。因此这里的两个“分片”是两个模型工作进程，不是两份独立策略库。显卡数量由列表长度决定；调整显卡数量不会改变样本顺序、学习批次大小或角色输出预算。

## 获取与启动

沿用已配置的 `tabflash` 环境，不安装或更新其他环境。代码目录与作者源码、权重分开。

```bash
git -C /nc1test1/lwj/strategy fetch origin
git -C /nc1test1/lwj/strategy restore --source=origin/main --worktree -- main-test/tabflash_strategy
conda activate tabflash
cd /nc1test1/lwj/strategy/main-test/tabflash_strategy

# 默认两版各跑 20 条：v20 GPU 0,1；v22 GPU 2,3
python launch.py

# 只检查数据、配置与恢复条件；不加载模型，不占 GPU
python launch.py --run smoke48 --limit 48 --check-only

# 两版同一批 48 条小量推理
python launch.py --run smoke48 --limit 48

# 全量，两版共享同一份样本顺序，各自重新从空策略库开始
python launch.py --run full --limit 0
```

全量前先查看小量结果中的格式错误、工具调用、检查与维护是否正常，再启动。小量只是兼容性验证，不足以判断策略优劣；原始任务/子集轮转排序，不保证极小前缀覆盖每种 TR 格式。

## 指定任意显卡数量与编号

```bash
# 每版一张卡
python launch.py --run full --limit 0 --v20-gpus 0 --v22-gpus 2

# v20 三张，v22 一张
python launch.py --run full --limit 0 --v20-gpus 0,1,2 --v22-gpus 3

# 只运行 v22，用三张指定卡
python launch.py --version v22 --gpus 1,2,3 --run full --limit 0
```

列表不能重复，两版不能重叠。编号是宿主机 `nvidia-smi` 中的 GPU 编号，子进程自行设置 `CUDA_VISIBLE_DEVICES`，不要用外层变量重新映射编号。同一机器同时启动不同实验需自行分配互不重叠的 GPU，并用 `--v20-port` / `--v22-port` 选择不同的回环端口（默认 18720 / 18722）。

默认路径：

- 数据 `/nc1test1/lwj/data/MMTab_eval`，文件 `MMTab-eval_test_data_49K.json`，图片 `images/`。
- 作者源码 `/nc1test1/lwj/strategy/main-test/tabflash/code/InternVL/internvl_chat`。
- 权重 `/nc1test1/lwj/strategy/main-test/tabflash/weights/both_lora_qcond_progressive_1_kl_2e-4_continue_1epoch_4b_merged`。

分别可用 `--data-root`、`--annotation`、`--source-path`、`--model-path`、`--output-root` 覆盖。

## 保存、恢复与报告

保留冻结框架的逐阶段/逐条保存、运行锁、请求追踪和批次提交。再次执行**同一条命令**恢复；可调整显卡列表，不能改变同名实验的 limit、seed、模型、代码或依赖版本。全量与小量用不同 `--run`。新实验只索引文件名，执行当前样本时才解码并记录图片哈希。缺失、重名或不可读的图片记为该条输入错误。续跑复用同一清单和已提交批次。

输出：

- `runs/v20/<run>/samples/<id>/result.json` 与 v22 对应目录：逐条结果及中间阶段。
- `runs/<version>/<run>/controller_learning/`：独立策略库、批次快照和提交。
- `runs/_logs/<run>/<version>/gpu_<id>.log`：模型加载/异常。
- 终端：每版 tqdm 进度、已保存数、耗时和预计剩余时间；模型初始化期间先等待各卡 READY。

普通中断用 Ctrl+C。强制杀进程或断电后如果出现 `run.lock`，先确认其中 PID 对应的旧实验已停止，再人工清理该锁；程序不会自动删除可能仍活跃的锁。已提交批次不会为了重跑某条错误而改写历史，诊断应另起 run。

手动生成框架审计报告（不是 MMTab 指标评分）：

```bash
python launch.py --run smoke48 --limit 48 --report
```

结果见各版的 `review.html`。评分必须使用对应版本的预测，模型名称应为 `TabFlash-4B + v20` / `TabFlash-4B + v22`，不能沿用 SynTab 名称。

## 模型接口适配与实验边界

- 单图：作者 `load_image` 与 `model.chat`；动态切块上限 12（另有作者缩略图），`drop_rate=0.3`、`bottomk`、问题条件开启、`prune_norm_layer_idx=-1`。
- 纯文本：作者 chat/generate 含无条件访问图片的代码，因此直接调用同一个已加载模型的语言部分，使用同一对话模板和角色 system prompt。不伪造空图片。
- 多图：作者 chat 断言只有一个视觉槽。适配层分别对每张图运行作者预处理，按请求顺序拼接图块，放入一个视觉槽，并注明图片和输入图块范围；剪枝对整体图块执行。保留原始图片顺序、哈希与各图块数。这是明确的接口适配，**不是作者提供的原生多图能力，也不保证与原生多图等价**。不在像素层拼大图，不丢弃裁剪图。
- 工具：将本次允许的工具 schema 提供给模型，要求框架已经支持的 `action/arguments` JSON，由原框架校验并执行；不假装模型原生支持 function calling。
- v20 输出上限：理解 8192，其余角色 4096；v22 求解改为 8192，其余沿用冻结配置。逐请求记录实际生成 token 和结束原因。超过模型上下文报错，不静默截断。
- 不把参考答案/评分传入推理清单或策略维护。全量可与相同样本的 TabFlash 原始基线配对比较。

GPU 尚未在本地实测；本地测试覆盖配置、共享清单、恢复、批次屏障、双工作进程调度与回环请求。正式实验前执行真实 GPU 探针，检查纯文本、单图、双图返回；尤其人工核对双图是否按顺序正确理解：

```bash
python probe.py --gpus 0 --image /实际路径/原图.png --image2 /实际路径/另一张图或裁剪图.png
```

探针结果放在 `runs/_probes/`，不混入评测结果；“探针完成”只证明请求成功、有非空返回，不证明识别正确。

CPU 测试：`python -m unittest -v test_local`。不会加载 torch、修改 Python 环境或访问外部模型服务。

## TabFlash 协议修订后的复测

旧运行目录保留给旧版代码。新 run 名，沿用 seed 42 和原顺序，先执行 `python launch.py --version v20 --limit 48 --run smoke48_r2`。理解默认 8192；同顺序长输出对照追加 `--understand-max-tokens 12288` 并换 run 名。v20/v22 求解分别维持 4096/8192。上下文容不下输入与生成预算时会报错。跨任务覆盖测试另用 `--task-balanced`，不保证所有 TR 格式或双图路径。手动全量解码和哈希审计使用 `python launch.py --audit-data --limit 0 --run full_audit`，新清单没有外部参考哈希，此命令生成审计记录。报告仍用 --report。

### TabFlash 双版本任务提示实验

新运行使用 v24 的 9 组任务提示。select、solve、check 各接收当前任务的一条提示，OOD 使用同族任务。策略默认输出带标签的短文本，程序保留模型明确给出的路由、证据类型、条件分支和经验引用，也兼容原 JSON。核查按目标记录候选值、观察值、位置和判断。格式通过不保证事实正确或目标覆盖完整。

在同一清单上比较两版（默认 0,1 跑 v20，2,3 跑 v22）：

```bash
python launch.py --version both --run smoke48_r3 --limit 48
```

可用 `--v20-gpus 0 --v22-gpus 2,3` 改分配。仅比较策略输出格式时，用新的 run 名追加 `--plan-format json`。默认组和 JSON 组都使用任务提示及逐目标核查。保留旧 run，报告仍手动生成。

### R4 双版本小样本测试

默认策略接口为 `json_examples`，使用四组路由回放中 JSON 有示例组的原始提示和重试指令。原 R3 标签配置仍可显式指定 `--plan-format tagged`，原无示例 JSON 模式可指定 `--plan-format json`。求解、逐目标核查和学习流程沿用 R3。

```bash
python launch.py --version both --run smoke48_r4 --limit 48
```

默认 v20 使用 GPU 0、1，v22 使用 GPU 2、3。使用新运行名以保留 R3，重复同一命令可续跑。比较时分别记录路由成功、实际角色执行、证据进入求解、核查及最终答案。
