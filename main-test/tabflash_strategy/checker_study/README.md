# TabFlash 检查角色的配对实验

在已完成 smoke48_r2 的机器上，从 main-test/tabflash_strategy 目录启动。默认使用 v20 的原始运行、GPU 0 和 1。程序读取已保存请求及内容寻址的图片，不启动策略、求解、维护或更新旧运行。每次只生成一个最终判断，不做协议重试。

```bash
python checker_study/run.py --prepare-only
python checker_study/run.py --gpus 0,1
python checker_study/run.py --report
```

如需另跑 v22，须指定自己的候选来源和独立输出。两版各自的四组之间可配对；两版候选不同，不要把跨版本差异归因于提示长度。

```bash
python checker_study/run.py --version v22 --source runs/v22/smoke48_r2 --out runs/_checker_study/v22_r2 --gpus 2,3
python checker_study/run.py --out runs/_checker_study/v22_r2 --report
```

每组包含相同的图片、问题、上下文、候选和生成预算。long_old 重放首轮原始检查请求，另外三组仅更换系统消息。short_old 保留原格式约束并缩短职责说明；long_items 保留原职责说明，替换原输出与修复字段要求；short_items 同时采用短职责和逐目标比较格式。格式变化也改变模型需要提供的信息，不能解释为纯粹的 token 长度效应。四组都不允许另起工具调用；筛选只包含原始无工具请求。

默认按原顺序取最多 10 个有初次检查记录的 TCE 样本（--limit）。对原始候选保留模型判断和原文以供人工审核；不采用旧检查器的通过标签作为真值。另从本机 --annotation 的参考答案中解析位置和值，只在位置与题目要求完整对应且至少两项时加入一对测试：完整候选、末尾缺一项的候选。正确候选当然包含正确值；请求不会附加标准答案副本、正确性标签或被删目标的标准值。已保存的源图和原始上游证据四组共用。该实验只能评估所选 TCE 试题上的检查能力。

每个请求保存独立结果（runs/_checker_study/<实验>/results），相同命令续跑。结果包含原始回复、GPU、用量和结束原因；机器中断留下 study.lock 时，先确认旧进程已退出。--report 才生成 summary.json。分别查看误放（缺项候选判 passed）、误退（完整候选判 needs_revision）、uncertain、invalid，后两种状态单列，不当作正确。即使发现内部矛盾也保留模型原判，另记 flags。汇总显示计划数和已保存数；未完成时不要比较。目标计数只能提示遗漏，无法证明逐项证据真实或提取位置正确。原格式保留角色字段校验，这里的 JSON 解析只接受直接对象或代码块，不模拟原框架全部容错步骤。
