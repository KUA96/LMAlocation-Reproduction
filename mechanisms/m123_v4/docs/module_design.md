# 模块设计

| 模块 | 输入 | 输出与职责 | 失败或依赖 |
|---|---|---|---|
| `contracts.py` | Agent 档案、类别、需求、可选映射与恢复证据 | `adapt` 生成含 `initial_interpretations`、`original_agent_output`、`coordinate_mapping_record` 的 job；`Structure` 和 `spans` 管半开区间 | 类别正文字段不符或区间非法时拒绝。Inspector 桥接调用 `inspector_v3.collect` |
| `agent_span_recovery.py` | 已绑定的 JSON 声明、原映射、带 POS/lemma/dependency 的本地 Token | 输出原映射有效、恢复有效、歧义或失败及证明 | 需要全组件精确回切与唯一性。否定后缀需与连续辅助词共享谓词 |
| `candidate_categories.py` | Token、树、类别本地观测 | 各类别 `Hint`、邻接范围与缺失证据；`phrase_records` 读取树 | 缺证据保持相应范围不完整 |
| `candidate_generation.py`、`contraction_boundary.py` | 原句、根、类别规则和 Evidence | C1/C2/C3、S_in/S_out、来源、去重、预算、完整性；CBR-R1 完整缩写 | 48 项限制会影响完整性；缺可靠词边界不扩充 |
| `frozen_candidates.py` | 样本、根、冻结生成档案 | 审计准入、坐标去重绑定及本轮 S ID 对照 | 校验同源和几何；保留被拒档案及其原因 |
| `rules.py` | Registry、Structure、原生规则、冻结范围 | 当前计划、类别规则和集合严格包含关系 | 未注册 Semantic 会失败；S ID 按几何计划重新分配 |
| `semantic_preposition.py`、`semantic_demonstrative.py` | 语义 Token 依存与根 | S-R1/S-R2 范围提案；给出结构搜索完整性 | 结构提案层不承担模型充分性 |
| `semantic_scope_experiments.py` | 显式开关、`ReviewedScope`、原 E1/E2 哈希、本地证据、冻结来源记录 | 规则一/二组合、资格、直通证据，必要时绑定 CBR-R1 坐标 | 不凭词共现。缺证据或有竞争时保留 Unknown 或回退 |
| `structural_checks.py`、`local_category_checks.py` | 候选、冻结树或类别证据、原文上下文 | ST-R1/SY-R1 及 lexical、pragmatic、language_error 检查 | 五类需绑定冻结候选计划；回切与结构证据不足返回 reject 或 unknown |
| `protocol.py`、`prompt.txt`、`joint_response_schema.json` | 请求、供应商 Receipt 和原解释 | 结构与业务校验、版本绑定、解释复验、三态聚合、扩充资格 | 拒绝截断或不合约回包；传输异常不生成候选判断 |
| `engine.py`、`output.py` | job、Registry、交换函数、证据注入点 | 跟踪阶段、局部检查、不可缩小性、选择或坐标 fallback | 坐标与解释来源分开，原始 Agent 证据保留 |
| `__main__.py`、`mock.py` | 本地 fixture | 测试/演示的单条离线档案 | CLI 显式标为 synthetic |
| Test154 `run.py`、`finalize.py` | 原始资产、正式引擎结果、已封存预测 | 154 独立文件、API 台账、读法修复选项、冻结后评分 | 独立归档。修复选项需要作者确认意图 |

候选原生规划与 C1/C2/C3 归档生成在 Semantic 的部分提案及单片段子集上有重叠。当前按区间集合归并并保留来源，是为了接入历史证据与正式检查。测试入口和旧非直通实验路径仍有独立复算用途。本轮未删除路径或改候选编号。
