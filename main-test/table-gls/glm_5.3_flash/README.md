# GLM-5.3-Flash + Table-GLS

独立API实现，无需本地GPU。调用方式复制 main_test/glm_5.3_flash：模型glm-5.3-flash，thinking enabled，reasoning_effort high，默认20并发（支持--concurrency 1..50）。并发单位为样本，每个样本的三个阶段顺序执行，最多同时20个API请求。429及暂时性服务错误共享等待、重试；鉴权/配置错误停止派发；单条请求被拒绝记录失败后继续。

Table-GLS官方三阶段提示模板保存在official，gls_core复用已验证的任务路由和阶段衔接。通过API传递表格图片及提示正文，移除Qwen专用聊天模板。结构/生成等非TQA任务使用完整input；这是全MMTab任务扩展。每阶段max_tokens=8192，沿用GLM推理预算，区别于Qwen版1024/1024/4096。不会向API发送参考答案。API未指定temperature/seed，遵循原GLM基线调用方式；配置seed用于固定抽样。

## 使用
```bash
cd /nc1test1/lwj/strategy/main-test/table-gls/glm_5.3_flash
python -m pip install -r requirements.txt
read -rsp "ZHIPU API key: " ZHIPU_API_KEY; echo
export ZHIPU_API_KEY
bash test.sh check
bash test.sh smoke
```
smoke默认100条，按来源/任务组合分层取样，和GLM直接基线抽样一致。check不调用API。无须启动模型服务。

```bash
bash test.sh full --concurrency 20
# 中断后重复同一命令；已记录错误需要显式重试
bash test.sh full --concurrency 20 --retry-errors
```
已有阶段结果自动复用；可以调整并发/超时/重试次数续跑，其余配置/数据/源码改变需要--run-name另开目录。Linux文件锁在进程退出时自动释放，Ctrl+C等待在途响应保存。API密钥仅从ZHIPU_API_KEY读取，不写入配置/manifest。

## 保存
outputs/smoke或full：stages/1,2,3记录每个成功阶段；api_responses/1,2,3记录完整服务响应、推理字段、耗时、usage和错误；samples/记录最终答案。所有记录逐条原子替换并fsync，重试记录保存在previous_attempts。summary.json、predictions.jsonl用于汇总，统计usage不包含所有失败/超时请求费用。运行错误样本按空答案进入评分，不删除分母。进度条按完成三阶段的样本更新，展示预计剩余时间。

## 评分
```bash
bash install_score.sh
bash score.sh --run outputs/smoke
cat outputs/smoke/metrics_normalized/METRICS.md
bash score.sh
cat outputs/full/metrics_normalized/METRICS.md
```
评分代码复用Table-GLS的统一MMTab规范化，包括Unicode/转义修复，TR分格式TEDS。无需API和GPU。评分前必须所有选中样本有最终记录。原始规则使用--normalization raw。

## 本地验证
python -m unittest discover -p "test_*.py" -v
测试使用模拟API响应，不调用付费服务；实际服务连通性及性能待容器smoke验证。
