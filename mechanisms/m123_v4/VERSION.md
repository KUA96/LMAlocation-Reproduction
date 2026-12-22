# M123 v4 实验冻结版

版本 **4.0.0-test154.1**，冻结日期 2026-12-19。版本号用于标识本轮 Test154 实验制品。

- Python API 为 `mechanisms.m123_v4.adapt` 与 `mechanisms.m123_v4.verify`。`python -m mechanisms.m123_v4` 是单样本离线 fixture 入口。
- 输入为原始 Agent 完整回包、结构化解析、需求标识和原文。坐标恢复仅接受经来源绑定的原始声明及可唯一回切的本地证据。CBR-R1 单独验证完整缩写词形。
- `SEM-NEGATION-SCOPE` 与 `SEM-INDEFINITE-SCOPE` 须显式注册，并依赖经审阅且绑定 E1/E2 正文的作用域关系。Test154 走规则一 7 条、规则二 0 条。
- 发布由搜索完整性、候选资格、严格子集、不可缩小性、唯一极小解及未解决竞争共同决定。失败时保留有效 Agent 坐标；解析或映射失败且无法恢复时保留空坐标。解释与坐标来源分别记录。
- 实验使用归档的 Inspector 投影。实时 Inspector 的完整运行还依赖对应 spaCy 模型与类别本地资源。Pydantic 执行 joint-2 契约检查，HTTPX 仅用于实验端传输。实测 Python 和包版本见清单。

## 归档与复现

`VERSION_MANIFEST.json` 标明源文件 SHA-256、环境、Inspector 入口和实验资产路径。源码快照位于 `experiments/m123_v4_final_freeze/source_snapshot.zip`，以仓库相对路径归档。将快照解压到隔离目录，按清单配齐本地 Python 环境和归档证据。逐条复算 154 条时可复用现有已验证请求及回包，无须发模型请求。源码包不含模型权重、密钥、训练集或历史供应商回包副本。

正式实验与评分位于 `experiments/m123_v4_test154_full_pipeline_final/`。独立审查回放位于 `experiments/m123_v4_test154_final_audit/`。架构、规则与限制见 `docs/`。当前正式 Pipeline 继续使用 M1/M2/M3 v2。
