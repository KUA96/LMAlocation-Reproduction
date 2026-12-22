# 规则目录

| 规则或阶段 | 类别与触发 | 判断/依据 | 模型与发布 | 覆盖 |
|---|---|---|---|---|
| Agent 根、`singleton_component`（历史称 MS-S1） | 六类；合法根和多片段独立成分 | 原文半开区间，单项是严格子集 | 提案，正常 joint-2 | candidate generation、framework |
| S-R1 | Semantic；普通介词结构可缩小 | 依存和原文成分 | 提案；S-R1/S-R2 默认本地 pass 只表示无此结构否决 | semantic preposition |
| S-R2 | Semantic；指示限定词、名词及共享谓词关系 | DET/det、名词中心词及谓词范围；生成内向子集或外向组合 | 提案，正式充分性照常 | candidate generation、semantic preposition/structure |
| CBR-R1 | Semantic 缩写边界，可唯一识别完整词形 | 连续词形、辅助动词加否定后缀、精确回切、原量词坐标 | 常规 C2/S_out 提案；经规则一绑定时才可直通 | contraction boundary、Semantic scope |
| ST-R1 至 ST-R4、ST-E1 | syntactic；树结构、修饰缩减、连接词和并列结构 | 树和依存，仅可生成合法子集或受限扩充；正式检查 ST-R1 的结构条件，无法验证时 unknown | 正常 joint-2 | structural checks、candidate generation |
| SY-R1、SY-E1 | syntax；辅助动词与核心动词的结构链 | 依存、树和原文坐标；结构检查 pass/reject/unknown | 正常 joint-2 | structural checks、candidate generation |
| LE-R1、LE-R2、各自 -E | language_error；工具与依存支持的锚点或明确语法规则 | 唯一结构锚点可 pass，单独工具提示不足 | 正常 joint-2 | local category checks、candidate generation |
| PR-E1 与指代检查 | pragmatic；可定位指代词、独立选择及候选先行词 | 支持源绑定先行关系可 pass，关系代词可 reject，否则 unknown | 正常 joint-2 | local category checks、candidate generation |
| lexical 本地检查 | lexical；词性、head、坐标与适用词义证据一致 | 有同一锚点词义观测可 pass，证据不足 unknown | 正常 joint-2 | local category checks |
| SEM-NEGATION-SCOPE | 显式 Semantic；经审阅的否定—量词作用域关系与 E1/E2 版本一致 | 两个单项 reject，合法组合 pass；后缀根需绑定已准入的 CBR-R1 完整缩写组合 | 可直通，仍受完整搜索、合法坐标、唯一选择和竞争门约束 | Semantic scope；Test154 7 条 |
| SEM-INDEFINITE-SCOPE | 显式 Semantic；直通模式下 Agent 原声明仅单项 `a/A`，已有审阅作用域交互 | 带版本证据的合规组合 pass；只有生成合法组合后原根排除；无证据不强制扩充 | 可直通，竞争组合阻断唯一选择 | Semantic scope；Test154 真实触发 0 |
| 通用资格/不可缩小性 | 六类；正式已激活候选 | 本地 reject 优先排除；常规 Unknown 仍 unresolved；极小候选的活跃严格子集均需 excluded | 独立选择门，无二次发布 | framework、frozen candidates |

规则直通的 `local_rule_status=pass` 与 LLM Supported 分开。候选 ID 仅在所属样本和请求内有效。
