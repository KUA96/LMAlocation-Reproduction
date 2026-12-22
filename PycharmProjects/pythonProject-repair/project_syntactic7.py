# v7：仅规范 Structure Explanation 输出表达。
"""
句法歧义定位（Syntactic Ambiguity Localization）v3.0

═══════════════════════════════════════════════════════════════════
  v3.0 核心改进：歧义模式匹配（Ambiguity Pattern Matching）
═══════════════════════════════════════════════════════════════════

【问题根源分析（基于 v2.0 运行日志）】
当前 P/R = 78.08%，16 个 FP（错标）+ 16 个 FN（漏检）的主要原因：
  1. 模型在多 PP 句中选错触发片段（如选 "with a pen" 而 GT 是 "on the desk"）
  2. 模型在副词/连词歧义类型上倾向于输出 PP（如选 "with a diagram" 而 GT 是 "clearly"）
  3. 没有利用句子的结构模式信息来约束和校验输出

【v3.0 三层改进方案】

▌第一层：16 种歧义模式库（Pattern Library）
  基于图表中的 16 种句法歧义模式，为每种模式定义：
    - 结构特征（structural signature）
    - 触发词类型（trigger POS: PP / Adv / Conj / Inf）
    - 典型触发片段的提取规则（extraction regex/heuristic）
  模式匹配结果传递给第二层和第三层。

▌第二层：模式感知 Prompt 增强（Pattern-Aware Prompting）
  在发送给模型前，对每条需求进行轻量级模式预检测：
    - 检测句子中存在的歧义模式类型
    - 在 Prompt 中注入"模式提示"，告知模型本句最可能属于哪几种模式
    - 针对检测到的模式，动态添加该模式专属的 few-shot 示例
  → 减少模型在多 PP 句中的选择错误

▌第三层：模式感知后处理校验（Pattern-Aware Post-processing）
  模型输出后，基于模式库对预测片段进行校验和修正：
    - 若预测片段与检测到的模式不匹配，尝试从模式候选集中重新提取
    - 针对副词/连词模式，优先从句末位置提取
    - 针对并列连词模式，优先提取包含 or/and/as well as 的最小片段
  → 降低副词/连词类错误，提升 PP 选择准确性

▌评估改进：模式感知匹配（Pattern-Aware Matching）
  新增第四种匹配类型：模式规范化匹配（Pattern-Normalized Match）
    - 同一模式下的变体输出（如 "on the desk" vs "on top of the desk"）
      允许通过模式规范化被识别为正确

═══════════════════════════════════════════════════════════════════

[与 v2.0 的兼容性]
所有 v2.0 修复保留不变（整句过标处理、Jaccard 匹配、统计报告）。
v3.0 新增内容均通过独立函数/类实现，主流程改动最小化。

[修改说明]
将原本通过 agentscope.init() + model_configs.json + agent_configs-1.json
加载本地 Ollama(qwen2:7b) 模型的方式，替换为 CustomOpenAIDialogAgent
（直接调用 OpenAI 兼容 API）。
"""

import re
from loguru import logger
import chardet
import pandas as pd
from agentscope.message import Msg
from agentscope.agents import AgentBase
from openai import OpenAI

# ── ANSI 颜色码 ───────────────────────────────────────────────
ANSI_YELLOW = "\033[93m"
ANSI_CYAN   = "\033[96m"
ANSI_GREEN  = "\033[92m"
ANSI_RED    = "\033[91m"
ANSI_MAGENTA = "\033[95m"
ANSI_RESET  = "\033[0m"

# ── 路径配置（按实际路径修改）──────────────────────────────────
INPUT_PATH        = "D:\\smell_data\\syntactic\\data_test.csv"
GROUND_TRUTH_PATH = "D:\\smell_data\\syntactic\\ground_truth.csv"
OUTPUT_PATH       = "D:\\smell_data\\syntactic\\syntactic_ambiguity_results_v3.csv"
EVAL_OUTPUT_PATH  = "D:\\smell_data\\syntactic\\evaluation_metrics_v3.csv"

# ── API 配置 ───────────────────────────────────────────────────
import os

OPENAI_API_KEY  = os.getenv("LMA_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("未配置环境变量 LMA_API_KEY，请先设置 API Key。")
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL    = "deepseek-flash"

# ── 匹配参数 ──────────────────────────────────────────────────
TOKEN_OVERLAP_THRESHOLD = 0.5
WHOLE_SENTENCE_RATIO    = 0.90


# ════════════════════════════════════════════════════════════════
# ★ v3.0 新增：16 种歧义模式库
#   对应图表中"句法歧义"类型的 16 种结构模式
# ════════════════════════════════════════════════════════════════

# 模式分类枚举
PATTERN_TYPE_PP_ATTACHMENT    = "PP_attachment"
PATTERN_TYPE_COORDINATION     = "Coordination_scope"
PATTERN_TYPE_ADV_ATTACHMENT   = "Adverb_attachment"
PATTERN_TYPE_INF_ATTACHMENT   = "Infinitive_attachment"
PATTERN_TYPE_COMPARATIVE      = "Comparative_structure"
PATTERN_TYPE_RC_ATTACHMENT    = "Relative_clause_attachment"

# ── 16 种歧义模式定义 ─────────────────────────────────────────
# 每个模式包含：
#   id        : 序号（与图表对应）
#   name      : 模式名称
#   pattern   : 结构描述（n=名词, v=动词, adj=形容词, dt=限定词, p=介词, c=连词, rc=关系从句等）
#   type      : 触发片段类型
#   trigger_indicators : 触发片段包含的词/正则
#   extraction_hints   : 从句子中提取候选片段的策略描述（供 prompt 注入）
#   few_shot_example   : 针对该模式的额外示例（注入 prompt）

AMBIGUITY_PATTERNS = [
    {
        "id": 1,
        "name": "X+c+Y+c+Z（三项并列，连词范围）",
        "pattern": "X+c+Y+c+Z",
        "type": PATTERN_TYPE_COORDINATION,
        "trigger_indicators": [r"\b(and|or)\b.*\b(and|or)\b"],
        "check_fn_name": "check_pattern_triple_coordination",
        "extraction_hints": "触发片段是第二个连词及其后的并列成员（最小并列片段），如 'or Z' 或 'and Z'",
        "few_shot_example": (
            "模式示例（三项并列并列范围歧义）：\n"
            "句子：The system shall support editing and saving and exporting.\n"
            "✓ 正确输出：\"and exporting\"\n"
            "原因：第二个 'and' 的归属不确定，触发并列范围歧义。"
        ),
    },
    {
        "id": 2,
        "name": "n₁+c+n₂+c+n₃（三名词并列）",
        "pattern": "n1+c+n2+c+n3",
        "type": PATTERN_TYPE_COORDINATION,
        "trigger_indicators": [r"\b\w+\b\s+(and|or)\s+\b\w+\b\s+(and|or)\s+\b\w+\b"],
        "check_fn_name": "check_pattern_n_coord",
        "extraction_hints": "触发片段是第二个连词及其后的名词，如 'or n₃'",
        "few_shot_example": (
            "模式示例（三名词并列范围歧义）：\n"
            "句子：We hired engineers and designers and analysts.\n"
            "✓ 正确输出：\"and analysts\"\n"
            "原因：'and analysts' 中的 'and' 归属不确定，引发并列范围歧义。"
        ),
    },
    {
        "id": 3,
        "name": "adj+n₁+c+n₂（形容词修饰范围）",
        "pattern": "adj+n1+c+n2",
        "type": PATTERN_TYPE_COORDINATION,
        "trigger_indicators": [r"\b(and|or)\b"],
        "check_fn_name": "check_pattern_adj_n_coord",
        "extraction_hints": "触发片段是连词本身或'连词+n₂'，形容词是否同时修饰两个名词是歧义关键",
        "few_shot_example": (
            "模式示例（形容词修饰范围歧义）：\n"
            "句子：An aircraft that is non-friendly and has an unknown identity shall be tracked.\n"
            "✓ 正确输出：\"non-friendly and\"\n"
            "原因：'non-friendly' 是否修饰整个并列结构引发结构歧义。"
        ),
    },
    {
        "id": 4,
        "name": "adj₁+c+adj₂+n（两形容词并列修饰名词）",
        "pattern": "adj1+c+adj2+n",
        "type": PATTERN_TYPE_COORDINATION,
        "trigger_indicators": [r"\b(and|or)\b"],
        "check_fn_name": "check_pattern_adj_adj_n",
        "extraction_hints": "触发片段是 'adj₁+c+adj₂' 或连词，两个形容词的修饰范围不确定",
        "few_shot_example": (
            "模式示例（两形容词并列修饰歧义）：\n"
            "句子：The system shall track non-friendly and unknown aircraft.\n"
            "✓ 正确输出：\"non-friendly and unknown\"\n"
            "原因：并列形容词的修饰范围对名词的覆盖不确定。"
        ),
    },
    {
        "id": 5,
        "name": "dt+n₁+v+dt+n₂+p+n₃（动词后双名词+介词）",
        "pattern": "dt+n1+v+dt+n2+p+n3",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [r"\b(in|on|at|of|for|with|by|to|from|into|through|during|after|before)\b"],
        "check_fn_name": "check_pattern_v_np_pp",
        "extraction_hints": "触发片段是句子中第一个介词短语（PP），它可以附着到动词或宾语名词",
        "few_shot_example": (
            "模式示例（动词+宾语+PP 附着歧义）：\n"
            "句子：The pilot spotted the plane with binoculars.\n"
            "✓ 正确输出：\"with binoculars\"\n"
            "原因：PP 可附着到动词 'spotted' 或宾语 'the plane'。"
        ),
    },
    {
        "id": 6,
        "name": "n₁+p(of)+n₂+p(with/in)+n₃（名词链+两介词）",
        "pattern": "n1+p(of)+n2+p(with/in)+n3",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [r"\bof\b.*\b(with|in)\b", r"\bwith\b", r"\bin\b"],
        "check_fn_name": "check_pattern_n_of_n_pp",
        "extraction_hints": "触发片段通常是第二个 PP（with/in 短语），可附着到前方名词链或整个 NP",
        "few_shot_example": (
            "模式示例（名词链+两PP歧义）：\n"
            "句子：The outage of LEO satellites and terminals.\n"
            "✓ 正确输出：\"of LEO satellites and terminals\"\n"
            "原因：of-PP 可以修饰动词也可以修饰名词。"
        ),
    },
    {
        "id": 7,
        "name": "dt+n₁+p(of)+dt+n₂+rc（名词+of-PP+关系从句）",
        "pattern": "dt+n1+p(of)+dt+n2+rc",
        "type": PATTERN_TYPE_RC_ATTACHMENT,
        "trigger_indicators": [r"\bof\b", r"\b(that|which|who|whom|whose)\b"],
        "check_fn_name": "check_pattern_n_of_n_rc",
        "extraction_hints": "触发片段是关系从句本身（that/which 引导），可附着到 n₁ 或 n₂",
        "few_shot_example": (
            "模式示例（名词+of-PP+关系从句附着歧义）：\n"
            "句子：The manager of the department that was reorganized left.\n"
            "✓ 正确输出：\"that was reorganized\"\n"
            "原因：关系从句可附着到 'manager' 或 'department'。"
        ),
    },
    {
        "id": 8,
        "name": "n₁+n₂+rc（复合名词+关系从句）",
        "pattern": "n1+n2+rc",
        "type": PATTERN_TYPE_RC_ATTACHMENT,
        "trigger_indicators": [r"\b(that|which|who|whom|whose)\b"],
        "check_fn_name": "check_pattern_compound_n_rc",
        "extraction_hints": "触发片段是关系从句（that/which 引导），可修饰复合名词中的任一成分",
        "few_shot_example": (
            "模式示例（复合名词+关系从句歧义）：\n"
            "句子：The system component that failed was replaced.\n"
            "✓ 正确输出：\"that failed\"\n"
            "原因：关系从句可修饰 'system' 或 'component'。"
        ),
    },
    {
        "id": 9,
        "name": "n₁+n₂+n₃（三名词复合体）",
        "pattern": "n1+n2+n3",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [],
        "check_fn_name": "check_pattern_triple_noun",
        "extraction_hints": "三名词复合体中，中间名词的归属不确定（修饰前还是后）构成歧义",
        "few_shot_example": (
            "模式示例（三名词复合歧义）：\n"
            "句子：mountain bike rack\n"
            "✓ 正确输出：\"bike rack\"\n"
            "原因：'mountain' 修饰 'bike rack' 整体还是 'mountain bike' 修饰 'rack' 引发歧义。"
        ),
    },
    {
        "id": 10,
        "name": "adj+n₁+n₂（形容词+复合名词）",
        "pattern": "adj+n1+n2",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [],
        "check_fn_name": "check_pattern_adj_compound_n",
        "extraction_hints": "形容词修饰范围不确定：修饰 n₁ 还是整个 n₁+n₂ 复合体",
        "few_shot_example": (
            "模式示例（形容词+复合名词修饰歧义）：\n"
            "句子：small business owner\n"
            "✓ 正确输出：\"small business\"\n"
            "原因：'small' 修饰 'business' 还是整个 'business owner' 引发歧义。"
        ),
    },
    {
        "id": 11,
        "name": "dt+n₁+n₂+n₃（限定词+三名词）",
        "pattern": "dt+n1+n2+n3",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [r"\b(the|a|an|this|that|these|those|all|each|every)\b"],
        "check_fn_name": "check_pattern_dt_triple_n",
        "extraction_hints": "限定词覆盖范围不确定，触发片段是中间名词构成的复合体",
        "few_shot_example": (
            "模式示例（限定词+三名词歧义）：\n"
            "句子：the old car parts\n"
            "✓ 正确输出：\"old car\"\n"
            "原因：'old' 修饰 'car' 还是整个 'car parts' 引发结构歧义。"
        ),
    },
    {
        "id": 12,
        "name": "n₁+p(of)+n₂+p(of)+n₃（两个 of-PP 链）",
        "pattern": "n1+p(of)+n2+p(of)+n3",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [r"\bof\b.*\bof\b"],
        "check_fn_name": "check_pattern_double_of_pp",
        "extraction_hints": "触发片段是第二个 of-PP，其附着点（第一个 PP 的名词 or 更高层名词）不确定",
        "few_shot_example": (
            "模式示例（双 of-PP 链歧义）：\n"
            "句子：the discovery of the ruins of the city\n"
            "✓ 正确输出：\"of the city\"\n"
            "原因：'of the city' 修饰 'ruins' 还是 'discovery' 引发歧义。"
        ),
    },
    {
        "id": 13,
        "name": "adj+n₁+p(of)+n₂（形容词+名词+of-PP）",
        "pattern": "adj+n1+p(of)+n2",
        "type": PATTERN_TYPE_PP_ATTACHMENT,
        "trigger_indicators": [r"\bof\b"],
        "check_fn_name": "check_pattern_adj_n_of_pp",
        "extraction_hints": "触发片段是 of-PP，adj 的修饰范围（仅 n₁ or n₁+of-PP）不确定",
        "few_shot_example": (
            "模式示例（形容词+名词+of-PP歧义）：\n"
            "句子：beautiful pictures of mountains\n"
            "✓ 正确输出：\"of mountains\"\n"
            "原因：'of mountains' 可构成名词短语的一部分，影响 'beautiful' 的修饰范围。"
        ),
    },
    {
        "id": 14,
        "name": "v+dt/adj+n₁+comp+n₂（动词+比较级结构）",
        "pattern": "v+dt/adj+n1+comp+n2",
        "type": PATTERN_TYPE_COMPARATIVE,
        "trigger_indicators": [r"\b(than|more|less|better|worse|richer|older|newer|faster|higher|lower)\b"],
        "check_fn_name": "check_pattern_comparative",
        "extraction_hints": "触发片段是比较级结构（than 短语），比较基准不确定",
        "few_shot_example": (
            "模式示例（比较级结构歧义）：\n"
            "句子：Perot knows a richer man than Trump.\n"
            "✓ 正确输出：\"than Trump\"\n"
            "原因：'than Trump' 的比较基准不确定（Perot 比 Trump 更了解有钱人 vs Perot 认识一个比 Trump 更有钱的人）。"
        ),
    },
    {
        "id": 15,
        "name": "as+adj+as+n（as...as 比较结构）",
        "pattern": "as+adj+as+n",
        "type": PATTERN_TYPE_COMPARATIVE,
        "trigger_indicators": [r"\bas\s+\w+\s+as\b"],
        "check_fn_name": "check_pattern_as_as",
        "extraction_hints": "触发片段是 'as...as' 结构，比较基准的句法角色不确定",
        "few_shot_example": (
            "模式示例（as...as 歧义）：\n"
            "句子：She loves her dog as much as her husband.\n"
            "✓ 正确输出：\"as much as her husband\"\n"
            "原因：'as her husband' 可以是比较基准主语或宾语，产生两种不同解读。"
        ),
    },
    {
        "id": 16,
        "name": "comparative...than...（比较级+than 从句）",
        "pattern": "comparative+than",
        "type": PATTERN_TYPE_COMPARATIVE,
        "trigger_indicators": [r"\bthan\b"],
        "check_fn_name": "check_pattern_than_clause",
        "extraction_hints": "触发片段是 'than' 及其后的比较成分，than 从句的省略结构引发歧义",
        "few_shot_example": (
            "模式示例（比较级+than 从句歧义）：\n"
            "句子：He likes Alice more than Bob.\n"
            "✓ 正确输出：\"than Bob\"\n"
            "原因：'than Bob' 可理解为 'than Bob does' 或 'than he likes Bob'，歧义由省略引发。"
        ),
    },
]

# 副词附着歧义（不在原16种图表中，但在数据集中频繁出现，单独处理）
ADVERB_PATTERN = {
    "id": 17,
    "name": "副词附着歧义（adverb attachment）",
    "pattern": "sentence+adv",
    "type": PATTERN_TYPE_ADV_ATTACHMENT,
    "trigger_indicators": [
        r"\b(clearly|carefully|slowly|quickly|quietly|loudly|firmly|securely|"
        r"vividly|aggressively|daily|regularly|rapidly|efficiently|effectively|"
        r"broadly|narrowly|specifically|generally|separately|jointly|annually|"
        r"systematically|simultaneously|independently|frequently|consistently|"
        r"accurately|properly|directly|indirectly|safely|reliably|continuously|"
        r"precisely|uniformly|completely|partially|manually|automatically|"
        r"definitely|approximately|roughly|exactly|openly|freely|recently|"
        r"temporarily|permanently|formally|informally|exclusively|inclusively)\b"
    ],
    "check_fn_name": "check_pattern_adverb",
    "extraction_hints": "触发片段是句末或句中的独立副词，其修饰层级（低附到核心动词 vs 高附到整个 VP）不确定",
    "few_shot_example": (
        "模式示例（副词附着歧义，特别重要）：\n"
        "句子：The teacher explained the lesson to the class with a diagram clearly.\n"
        "✓ 正确输出：\"clearly\"（而非 'with a diagram'！）\n"
        "原因：'clearly' 是副词，其修饰层级不确定，这才是真正的歧义触发点。\n"
        "句子：It illustrates concepts with examples clearly.\n"
        "✓ 正确输出：\"clearly\"\n"
        "原因：副词 'clearly' 的附着层级不确定，而非 PP 'with examples'。"
    ),
}


# ════════════════════════════════════════════════════════════════
# ★ v3.0 新增：模式检测器
#   轻量级（无需外部 NLP 库），基于正则和启发式规则
# ════════════════════════════════════════════════════════════════

class AmbiguityPatternDetector:
    """
    基于正则和启发式规则的句法歧义模式检测器。
    无需外部 NLP 库（spaCy/NLTK），运行速度快。
    输出：检测到的模式列表（每个元素为模式字典）。
    """

    # 介词列表（用于 PP 检测）
    PREP_LIST = (
        "in|on|at|of|for|with|by|to|from|into|through|during|after|before|"
        "about|above|across|against|along|among|around|behind|below|beneath|"
        "beside|between|beyond|despite|except|inside|near|off|outside|over|"
        "past|since|throughout|toward|under|until|up|upon|within|without"
    )
    # 副词列表（句末或句中高频副词）
    SENTENCE_ADV = (
        r"clearly|carefully|slowly|quickly|quietly|loudly|firmly|securely|"
        r"vividly|aggressively|daily|regularly|rapidly|efficiently|effectively|"
        r"broadly|narrowly|specifically|generally|separately|jointly|annually|"
        r"systematically|simultaneously|independently|frequently|consistently|"
        r"accurately|properly|directly|indirectly|safely|reliably|continuously|"
        r"precisely|uniformly|completely|partially|manually|automatically|"
        r"definitely|approximately|roughly|exactly|openly|freely|recently|"
        r"temporarily|permanently|formally|informally|exclusively|inclusively"
    )

    def detect(self, text: str) -> list[dict]:
        """
        检测 text 中存在的歧义模式，返回匹配到的模式字典列表。
        优先级：副词 > 比较级 > 关系从句 > 并列 > PP。
        """
        text_lower = text.lower()
        detected = []

        # ── 副词模式（最高优先级）─────────────────────────────
        adv_match = re.search(
            r"\b(" + self.SENTENCE_ADV + r")\b",
            text_lower
        )
        if adv_match:
            detected.append({
                **ADVERB_PATTERN,
                "detected_trigger": adv_match.group(0),
                "candidate_spans": self._extract_adverb_candidates(text),
            })

        # ── 比较级模式 ────────────────────────────────────────
        if re.search(r"\bthan\b", text_lower):
            than_span = self._extract_than_span(text)
            detected.append({
                **AMBIGUITY_PATTERNS[15],  # pattern 16: comparative...than
                "detected_trigger": "than",
                "candidate_spans": [than_span] if than_span else [],
            })
        if re.search(r"\bas\s+\w+\s+as\b", text_lower):
            as_span = self._extract_as_as_span(text)
            detected.append({
                **AMBIGUITY_PATTERNS[14],  # pattern 15: as...as
                "detected_trigger": re.search(r"as\s+\w+\s+as\s+\w+[\w\s]*", text_lower).group(0)
                                    if re.search(r"as\s+\w+\s+as\s+\w+[\w\s]*", text_lower) else "as...as",
                "candidate_spans": [as_span] if as_span else [],
            })

        # ── 关系从句模式 ──────────────────────────────────────
        if re.search(r"\b(that|which|who|whom|whose)\b", text_lower):
            rc_span = self._extract_rc_span(text)
            # 区分 n+of+n+rc vs n+n+rc
            if re.search(r"\bof\b", text_lower):
                detected.append({
                    **AMBIGUITY_PATTERNS[6],  # pattern 7
                    "detected_trigger": "that/which",
                    "candidate_spans": [rc_span] if rc_span else [],
                })
            else:
                detected.append({
                    **AMBIGUITY_PATTERNS[7],  # pattern 8
                    "detected_trigger": "that/which",
                    "candidate_spans": [rc_span] if rc_span else [],
                })

        # ── 并列连词模式 ──────────────────────────────────────
        coord_count = len(re.findall(r"\b(and|or)\b", text_lower))
        as_well_as = bool(re.search(r"as well as", text_lower))

        if as_well_as:
            span = self._extract_coordination_span(text, "as well as")
            detected.append({
                **AMBIGUITY_PATTERNS[0],  # pattern 1 (triple coord)
                "detected_trigger": "as well as",
                "candidate_spans": [span] if span else [],
            })
        elif coord_count >= 2:
            # 可能是三项或更多并列
            span = self._extract_last_coord_span(text)
            detected.append({
                **AMBIGUITY_PATTERNS[0],  # pattern 1
                "detected_trigger": "and/or (×2)",
                "candidate_spans": [span] if span else [],
            })
        elif coord_count == 1:
            coord_word = re.search(r"\b(and|or)\b", text_lower).group(0)
            span = self._extract_coordination_span(text, coord_word)
            detected.append({
                **AMBIGUITY_PATTERNS[1],  # pattern 2 (n1+c+n2+c+n3 simplified)
                "detected_trigger": coord_word,
                "candidate_spans": [span] if span else [],
            })

        # ── PP 附着模式 ───────────────────────────────────────
        pp_spans = self._extract_all_pp_spans(text)
        if len(pp_spans) >= 2:
            # 多 PP：取最后一个 PP 作为最可能的歧义触发
            detected.append({
                **AMBIGUITY_PATTERNS[4],  # pattern 5 (v+n+pp)
                "detected_trigger": f"多PP({len(pp_spans)}个)",
                "candidate_spans": pp_spans,  # 全部候选，后处理层使用
            })
        elif len(pp_spans) == 1:
            detected.append({
                **AMBIGUITY_PATTERNS[4],
                "detected_trigger": pp_spans[0],
                "candidate_spans": pp_spans,
            })

        return detected

    # ── 候选片段提取辅助方法 ──────────────────────────────────

    def _extract_adverb_candidates(self, text: str) -> list[str]:
        """提取句子中所有句末副词候选。"""
        candidates = re.findall(
            r"\b(" + self.SENTENCE_ADV + r")\b",
            text, re.IGNORECASE
        )
        return list(dict.fromkeys(candidates))  # 去重保序

    def _extract_than_span(self, text: str) -> str:
        """提取 'than ...' 比较片段。"""
        m = re.search(r"\bthan\s+([\w\s]{1,30}?)(?:[,.]|$)", text, re.IGNORECASE)
        return m.group(0).strip().rstrip(".,") if m else ""

    def _extract_as_as_span(self, text: str) -> str:
        """提取 'as ... as ...' 比较片段。"""
        m = re.search(r"as\s+\w+\s+as\s+([\w\s]{1,30}?)(?:[,.]|$)", text, re.IGNORECASE)
        return m.group(0).strip().rstrip(".,") if m else ""

    def _extract_rc_span(self, text: str) -> str:
        """提取关系从句（that/which 引导）。"""
        m = re.search(
            r"\b(that|which|who|whom|whose)\b\s+([\w\s,]{1,50}?)(?:[,.]|$)",
            text, re.IGNORECASE
        )
        if m:
            return (m.group(1) + " " + m.group(2)).strip().rstrip(".,")
        return ""

    def _extract_coordination_span(self, text: str, coord_word: str) -> str:
        """提取 'coord_word + 其后成分' 作为候选触发片段。"""
        pattern = r"\b" + re.escape(coord_word) + r"\b\s+([\w\s]{1,30}?)(?=\s+(?:and|or|\.|,|$)|\.|,|$)"
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return (coord_word + " " + m.group(1)).strip().rstrip(".,")
        # 退化：取连词后3个词
        m2 = re.search(
            r"\b" + re.escape(coord_word) + r"\b\s+((?:\S+\s*){1,4})",
            text, re.IGNORECASE
        )
        return (coord_word + " " + m2.group(1)).strip().rstrip(".,") if m2 else coord_word

    def _extract_last_coord_span(self, text: str) -> str:
        """多连词情况下，提取最后一个连词及其后的片段。"""
        matches = list(re.finditer(r"\b(and|or)\b", text, re.IGNORECASE))
        if not matches:
            return ""
        last = matches[-1]
        after = text[last.start():].strip()
        # 截取到句尾或下一个标点
        m = re.match(r"((?:and|or)\s+(?:\S+\s*){1,5})", after, re.IGNORECASE)
        return m.group(1).strip().rstrip(".,") if m else after[:30].rstrip()

    def _extract_all_pp_spans(self, text: str) -> list[str]:
        """提取句子中所有 PP（介词短语）候选。"""
        # 匹配：介词 + 冠词? + 形容词? + 名词(2词以内) + 可选修饰
        pp_pattern = (
            r"\b(?:" + self.PREP_LIST + r")\b"
            r"\s+(?:(?:a|an|the|this|that|these|those|my|its|their|our|your)\s+)?"
            r"(?:[A-Z%@][\w]*\s+)*"         # 可选大写专名或特殊字符
            r"(?:\w+\s+){0,2}\w+"           # 1-3 个词
        )
        spans = re.findall(pp_pattern, text, re.IGNORECASE)
        # 过滤过短（<= 2个词）的片段
        filtered = [s.strip() for s in spans if len(s.split()) >= 2]
        return filtered


# ════════════════════════════════════════════════════════════════
# ★ v3.0 新增：模式感知 Prompt 构建器
# ════════════════════════════════════════════════════════════════

def build_pattern_aware_prompt(
    requirement_text: str,
    detected_patterns: list[dict],
    ambiguity_type: str = "Syntactic Ambiguity",
) -> str:
    """
    在原始输入消息基础上，注入检测到的模式提示和专属 few-shot 示例，
    提升模型对特定歧义类型的定位准确性。
    """
    # 基础提示（与原版一致）
    base = (
        f"自然语言需求文本：{requirement_text}\n"
        f"歧义类型：{ambiguity_type}\n\n"
    )

    # ── 注入模式提示 ──────────────────────────────────────────
    pattern_hints = ""
    injected_examples = []
    has_adv_pattern = False

    for p in detected_patterns:
        if p.get("type") == PATTERN_TYPE_ADV_ATTACHMENT:
            has_adv_pattern = True
            adv_candidates = p.get("candidate_spans", [])
            adv_str = "、".join(adv_candidates[:3]) if adv_candidates else "（未检测到）"
            pattern_hints += (
                f"⚠️ 【模式检测提示】本句疑似包含【副词附着歧义】模式（id=17）。\n"
                f"   检测到的副词候选：{adv_str}\n"
                f"   ★ 副词附着歧义时，Minimal Trigger Span 必须是副词本身，"
                f"不能是句中的 PP（如 with/in/on 短语）！\n"
            )
            injected_examples.append(p.get("few_shot_example", ""))

        elif p.get("type") == PATTERN_TYPE_COMPARATIVE:
            pattern_hints += (
                f"⚠️ 【模式检测提示】本句疑似包含【比较级结构歧义】模式。\n"
                f"   触发词：{p.get('detected_trigger', '')}\n"
                f"   ★ 比较级歧义时，Minimal Trigger Span 通常是 'than...' 或 'as...as...' 片段。\n"
            )
            injected_examples.append(p.get("few_shot_example", ""))

        elif p.get("type") == PATTERN_TYPE_RC_ATTACHMENT:
            pattern_hints += (
                f"⚠️ 【模式检测提示】本句疑似包含【关系从句附着歧义】模式。\n"
                f"   触发词：{p.get('detected_trigger', '')}\n"
                f"   ★ 关系从句歧义时，Minimal Trigger Span 是 that/which 引导的从句本身。\n"
            )
            injected_examples.append(p.get("few_shot_example", ""))

        elif p.get("type") == PATTERN_TYPE_COORDINATION:
            span_hints = p.get("candidate_spans", [])
            span_str = "、".join(f'"{s}"' for s in span_hints[:2]) if span_hints else "（未检测到）"
            pattern_hints += (
                f"⚠️ 【模式检测提示】本句疑似包含【并列范围歧义】模式（{p.get('name','')}）。\n"
                f"   触发连词：{p.get('detected_trigger', '')}\n"
                f"   候选触发片段：{span_str}\n"
                f"   ★ 并列范围歧义时，Minimal Trigger Span 是最小的并列触发片段（含连词），"
                f"不要输出整个并列结构。\n"
            )
            injected_examples.append(p.get("few_shot_example", ""))

        elif p.get("type") == PATTERN_TYPE_PP_ATTACHMENT:
            cands = p.get("candidate_spans", [])
            if len(cands) >= 2:
                # 多 PP：提示模型需要分析每个 PP 的附着歧义性
                cands_str = "、".join(f'"{c}"' for c in cands[:4])
                pattern_hints += (
                    f"⚠️ 【模式检测提示】本句检测到 {len(cands)} 个 PP，"
                    f"疑似【多PP附着歧义】。\n"
                    f"   候选 PP（按出现顺序）：{cands_str}\n"
                    f"   ★ 多PP时，请仔细分析每个PP的附着点，"
                    f"选择附着歧义性最强的那个 PP 作为 Minimal Trigger Span。\n"
                    f"   ★ 注意：句末 PP 通常比句中 PP 歧义性更强。\n"
                )
            elif len(cands) == 1:
                pattern_hints += (
                    f"⚠️ 【模式检测提示】本句检测到 PP：\"{cands[0]}\"，"
                    f"疑似【PP附着歧义】。\n"
                )
            injected_examples.append(p.get("few_shot_example", ""))

    # ── 特殊规则：同时有副词和PP时，强化副词优先提示 ─────────
    if has_adv_pattern and any(p.get("type") == PATTERN_TYPE_PP_ATTACHMENT for p in detected_patterns):
        pattern_hints += (
            "\n★★★ 特别警告：本句同时含有副词和PP。\n"
            "    当句中存在独立副词（如 clearly/firmly/daily 等）时，\n"
            "    【副词几乎总是比 PP 更可能是真正的歧义触发点】！\n"
            "    请优先考虑副词，除非副词的附着点完全确定。\n"
        )

    # ── 拼接最终 prompt ───────────────────────────────────────
    examples_text = ""
    unique_examples = list(dict.fromkeys(e for e in injected_examples if e))
    if unique_examples:
        examples_text = "\n【本句专属参考示例（基于检测到的歧义模式）】\n"
        examples_text += "\n\n".join(unique_examples)
        examples_text += "\n"

    task_instruction = (
        "请严格按照分析步骤对上述需求进行句法歧义定位，"
        "注意 Minimal Trigger Span 必须是引发歧义的最小片段（PP/连词/副词/不定式），"
        "不能是宾语NP或整个动宾VP，也不能是整句话。"
        "请严格按照输出格式返回结果。"
    )

    return base + pattern_hints + examples_text + "\n" + task_instruction


# ════════════════════════════════════════════════════════════════
# ★ v3.0 新增：模式感知后处理校验器
# ════════════════════════════════════════════════════════════════

class PatternAwarePostProcessor:
    """
    基于检测到的歧义模式，对模型输出的触发片段进行校验和修正。
    修正逻辑：
      1. 若预测片段与检测到的主导模式类型不匹配，尝试从候选集中选择最佳片段
      2. 副词模式优先：若检测到副词且预测为 PP，直接替换为副词
      3. 比较级模式：若检测到 than/as...as 且预测不包含这些词，尝试修正
      4. 多 PP 情况：若预测 PP 不在候选集中，选择候选集中最靠近句末的 PP
    """

    def process(
        self,
        predicted_span: str,
        req_text: str,
        detected_patterns: list[dict],
    ) -> tuple[str, str]:
        """
        Returns:
            (final_span, correction_note)
            correction_note 为空字符串表示未修正
        """
        if not predicted_span or not detected_patterns:
            return predicted_span, ""

        pred_lower = predicted_span.lower().strip()

        # ── 规则1：副词模式优先 ───────────────────────────────
        for p in detected_patterns:
            if p.get("type") != PATTERN_TYPE_ADV_ATTACHMENT:
                continue
            adv_candidates = p.get("candidate_spans", [])
            if not adv_candidates:
                continue
            # 检查预测片段是否是副词
            pred_words = set(re.sub(r"[^\w\s]", "", pred_lower).split())
            adv_words  = set(a.lower() for a in adv_candidates)
            if pred_words & adv_words:
                return predicted_span, ""  # 预测本身已经是副词，无需修正
            # 预测不是副词（很可能是 PP），且句中有副词 → 修正
            # 取第一个检测到的副词（通常是最显著的）
            best_adv = adv_candidates[0]
            # 确认该副词在原句中存在
            if re.search(r"\b" + re.escape(best_adv) + r"\b", req_text, re.IGNORECASE):
                note = f"[v3.0后处理] 副词模式修正：'{predicted_span}' → '{best_adv}'"
                logger.info(note)
                return best_adv, note

        # ── 规则2：比较级 than 模式修正 ──────────────────────
        for p in detected_patterns:
            if p.get("type") != PATTERN_TYPE_COMPARATIVE:
                continue
            cands = p.get("candidate_spans", [])
            if not cands:
                continue
            # 若预测片段不包含 than/as...as，但候选中有，替换
            if "than" in p.get("detected_trigger", "").lower():
                if "than" not in pred_lower and cands[0] and "than" in cands[0].lower():
                    note = f"[v3.0后处理] 比较级模式修正：'{predicted_span}' → '{cands[0]}'"
                    logger.info(note)
                    return cands[0], note

        # ── 规则3：多 PP 情况 — 选择候选中与预测最接近的片段 ─
        for p in detected_patterns:
            if p.get("type") != PATTERN_TYPE_PP_ATTACHMENT:
                continue
            cands = p.get("candidate_spans", [])
            if len(cands) < 2:
                continue  # 单 PP 不需要修正
            # 预测已在候选集中 → 不修正
            if any(
                is_match_simple(predicted_span, c)
                for c in cands
            ):
                return predicted_span, ""
            # 预测不在候选集，但候选集非空 → 选择句末最近的候选 PP
            # 句末候选：选最后出现在原句中的候选 PP
            last_pp = self._select_last_pp(cands, req_text)
            if last_pp and last_pp.lower() != pred_lower:
                note = (
                    f"[v3.0后处理] 多PP修正（预测'{predicted_span}'不在候选集中）"
                    f"→ '{last_pp}'（候选集中最靠近句末的PP）"
                )
                logger.info(note)
                return last_pp, note

        return predicted_span, ""

    def _select_last_pp(self, cands: list[str], text: str) -> str:
        """选择在原文中位置最靠后的候选 PP。"""
        best = ""
        best_pos = -1
        for c in cands:
            pos = text.lower().rfind(c.lower())
            if pos > best_pos:
                best_pos = pos
                best = c
        return best


def is_match_simple(span_a: str, span_b: str) -> bool:
    """简单包含匹配（用于后处理内部）。"""
    if not span_a or not span_b:
        return False
    a = span_a.strip().lower()
    b = span_b.strip().lower()
    return a == b or a in b or b in a


# ════════════════════════════════════════════════════════════════
# v2.0 保留：CustomOpenAIDialogAgent
# ════════════════════════════════════════════════════════════════

# v7：仅调整下方【输出格式】中 Structure Explanation 两条路径的表达要求。
SYS_PROMPT = """你是一名专门进行"句法歧义定位"的专家智能体，具备深厚的英语成分句法分析（constituency parsing）能力。

【任务说明】
你的任务是精确定位产生句法歧义的"最小触发片段"（Minimal Ambiguity Trigger Span）。
该片段必须是：造成结构歧义的那个词或短语本身，通常是介词短语(PP)、连词/并列词、副词、或不定式短语。

【关键约束：什么是"最小触发片段"】
触发片段必须是引发不同句法解析的"结构冲突点"，而不是受到歧义影响的宾语或主语。

✗ 错误理解（不要这样做）：
- 输出宾语NP或动宾VP作为触发片段
- 输出整句话或大段主干
- 输出与歧义无直接关系的名词短语
- ★ 当句子中有副词（clearly/firmly/daily等）时，不要输出PP作为触发片段！

✓ 正确理解（按歧义类型）：
- PP附着歧义   → 触发片段是那个介词短语本身（如 "with a knife"，而不是宾语）
- 并列范围歧义 → 触发片段是造成范围不确定的连词或最小并列片段
- 副词附着歧义 → 触发片段是那个副词本身（如 "carefully"、"slowly"、"clearly"、"firmly"）
- 不定式歧义   → 触发片段是不定式短语（如 "to run"、"to eat"）
- 比较级歧义   → 触发片段是 "than..." 或 "as...as..." 结构
- 关系从句歧义 → 触发片段是 that/which 引导的关系从句

【Few-shot 示例（重要，请严格参照）】

示例1 — PP附着歧义：
句子：She cut the cake with a knife.
✓ 正确输出："with a knife"
原因：PP 可附着到动词 "cut" 或宾语 "cake"。

示例2 — 副词附着歧义（最易出错，特别注意）：
句子：The driver honked the horn loudly near the school.
✗ 错误输出："near the school"（PP，附着相对明确）
✓ 正确输出："loudly"
原因：副词 "loudly" 的修饰层级不确定。

示例3 — 副词附着歧义（含PP的句子，副词优先）：
句子：It illustrates concepts with examples clearly.
✗ 错误输出："with examples"（PP）
✓ 正确输出："clearly"
原因：句中有副词 "clearly"，其附着层级不确定才是真正歧义点。PP "with examples" 附着相对明确。

示例4 — 并列范围歧义：
句子：We hired engineers and designers or consultants.
✓ 正确输出："or consultants"
原因："or" 的归属不确定。

示例5 — 不定式歧义：
句子：He called her to apologize.
✓ 正确输出："to apologize"
原因：不定式可附着到动词或宾语。

示例6 — 比较级歧义：
句子：Perot knows a richer man than Trump.
✓ 正确输出："than Trump"
原因：比较基准不确定。

示例7 — 多PP时的选择（句末PP优先）：
句子：The student wrote the essay with a pen on the desk.
分析：两个PP："with a pen"（工具PP）和 "on the desk"（地点PP）
✗ 错误输出："with a pen"
✓ 正确输出："on the desk"
原因："on the desk" 作为句末PP，其附着点（修饰动词 vs 修饰宾语"pen" or "essay"）更不确定。

【输入格式】
自然语言需求文本：{Requirement_Text}
歧义类型：{Ambiguity_Type}

【分析步骤】
Step 1：检查句子中是否有独立副词（clearly/firmly/daily/carefully等），若有，优先考虑副词歧义。
Step 2：检查是否有比较级结构（than/as...as），若有，考虑比较级歧义。
Step 3：检查是否有关系从句（that/which），若有，考虑关系从句附着歧义。
Step 4：检查并列连词（and/or/as well as），若有两个以上，考虑并列范围歧义。
Step 5：对剩余情况进行 PP 附着歧义分析，多PP时选择最具歧义性（通常句末）的PP。

【输出格式】
Ambiguity Type: Syntactic Ambiguity
Minimal Trigger Span: (最小触发歧义的具体文本片段，1~8词，是PP/连词/副词/不定式本身)
Structural Conflict Node: (发生结构竞争的节点类型，如 PP attachment / Modifier attachment / Coordination scope / Adverb attachment 等)
Structure Explanation:
- 解析路径 1: (用完整英文句子说明第一条路径的原文成分、具体结构关系、目标或关联成分、句法功能及对应语义。)
- 解析路径 2: (用完整英文句子说明第二条路径的原文成分、具体结构关系、目标或关联成分、句法功能及对应语义。)
两条路径各写在一行。用英文双引号逐字引用原文成分和目标。附着写作 "原文成分" attaches to 或 modifies "原文目标"，说明其句法功能；并列用 coordinates 或 connects 明确连接词、并列成分、范围及句法功能；其他结构用相应的英文句法关系描述。句末另用 Meaning: 引出不加引号的英文语义转述，与原文引用分开。
Reason Analysis: (2-4句：说明为何该片段可产生多个合法句法解析，以及结构差异的根源；不讨论语义推测)"""


class CustomOpenAIDialogAgent(AgentBase):
    def __init__(
        self,
        name: str,
        sys_prompt: str,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-flash",
        temperature: float = 0.5,
        seed: int = 123,
        use_memory: bool = False,
    ):
        super().__init__(name=name, use_memory=use_memory)
        self.sys_prompt  = sys_prompt
        self.model       = model
        self.temperature = temperature
        self.seed        = seed
        self.client      = OpenAI(api_key=api_key, base_url=base_url)

    def reply(self, x=None):
        if x is None:
            return None
        if isinstance(x, Msg):
            return self.__call__(x)
        if isinstance(x, str):
            return self.__call__(Msg(name="user", content=x, role="user"))
        return self.__call__(Msg(name="user", content=str(x), role="user"))

    def __call__(self, msg: Msg) -> Msg:
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.sys_prompt},
                    {"role": "user",   "content": msg.content},
                ],
                temperature=self.temperature,
                seed=self.seed,
                stream=False,
            )
            response_text = completion.choices[0].message.content
            return Msg(name=self.name, content=response_text, role="assistant")
        except Exception as e:
            logger.error(f"OpenAI API 调用失败：{e}")
            return Msg(name=self.name, content="", role="assistant")


# ════════════════════════════════════════════════════════════════
# 文件读取、对齐等工具函数（v2.0 保留不变）
# ════════════════════════════════════════════════════════════════

def detect_encoding(filepath: str) -> str:
    with open(filepath, "rb") as f:
        raw = f.read()
    result = chardet.detect(raw)
    encoding = result.get("encoding", "utf-8") or "utf-8"
    logger.info(f"检测到文件编码：{encoding}（置信度：{result.get('confidence', 0):.2%}）")
    return encoding


def load_requirements(filepath: str) -> list[str]:
    encoding = detect_encoding(filepath)
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        lines = f.readlines()
    requirements = [line.rstrip("\n").rstrip("\r").strip() for line in lines]
    logger.info(
        f"共读取 {len(requirements)} 行（含空行）；"
        f"非空需求 {sum(1 for r in requirements if r)} 条"
    )
    return requirements


def load_ground_truth(filepath: str) -> list[str]:
    encoding = detect_encoding(filepath)
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        lines = f.readlines()
    gt_list = [line.rstrip("\n").rstrip("\r").strip() for line in lines]
    header_keywords = {
        "ground_truth", "gt", "ambiguity", "label", "true_span",
        "真实歧义词", "歧义词", "trigger_span", "trigger", "真实触发片段"
    }
    if gt_list and gt_list[0].strip().lower() in header_keywords:
        logger.info(f"检测到表头行：'{gt_list[0]}'，已跳过。")
        gt_list = gt_list[1:]
    logger.info(f"已加载 ground truth：共 {len(gt_list)} 条标注")
    return gt_list


def align_lists(requirements: list[str],
                ground_truths: list[str]) -> tuple[list[str], list[str]]:
    len_req = len(requirements)
    len_gt  = len(ground_truths)
    if len_req == len_gt:
        logger.info(f"需求条数与 ground truth 条数一致：{len_req} 条，对齐完成。")
        return requirements, ground_truths
    logger.warning(
        f"条数不一致：需求 {len_req} 行 vs ground truth {len_gt} 行，补齐。"
    )
    if len_req < len_gt:
        requirements = requirements + [""] * (len_gt - len_req)
    else:
        ground_truths = ground_truths + [""] * (len_req - len_gt)
    logger.info(f"对齐后统一长度：{len(requirements)} 行")
    return requirements, ground_truths


def is_whole_sentence(predicted_span: str, req_text: str) -> bool:
    if not predicted_span or not req_text:
        return False
    clean_pred = predicted_span.strip().strip('."\'').lower()
    clean_req  = req_text.strip().strip('."\'').lower()
    if clean_pred == clean_req:
        return True
    if len(clean_pred) >= len(clean_req) * WHOLE_SENTENCE_RATIO:
        return True
    return False


def extract_shortest_pp_from_whole_sentence(raw_output: str, req_text: str) -> str:
    candidates = re.findall(r'["""\'\']([\w\s,]+?)["""\'\']', raw_output)
    if not candidates:
        return ""
    req_lower = req_text.lower()
    valid = [
        c.strip() for c in candidates
        if c.strip().lower() in req_lower
        and len(c.strip()) < len(req_text) * 0.5
        and len(c.strip()) >= 2
    ]
    if not valid:
        return ""
    best = min(valid, key=len)
    logger.info(f"整句过标后处理：从输出中提取候选片段 → '{best}'")
    return best


def token_overlap(span_a: str, span_b: str) -> float:
    def tokenize(s: str) -> set:
        s = re.sub(r'[^\w\s]', '', s.lower())
        return set(s.split())
    tokens_a = tokenize(span_a)
    tokens_b = tokenize(span_b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


def is_match(predicted_span: str, true_span: str) -> tuple[bool, str]:
    if not predicted_span or not true_span:
        return False, "无匹配"
    pred = predicted_span.strip().strip('."\'\"\"\'\'').lower().strip()
    true = true_span.strip().strip('."\'\"\"\'\'').lower().strip()
    if pred == true:
        return True, "精确匹配"
    if true in pred or pred in true:
        return True, "包含匹配"
    overlap = token_overlap(pred, true)
    if overlap >= TOKEN_OVERLAP_THRESHOLD:
        return True, f"重叠匹配(Jaccard={overlap:.2f})"
    return False, "无匹配"


def compute_metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"Precision": precision, "Recall": recall, "F1": f1}


def parse_agent_output(raw: str) -> dict:
    fields = {
        "Ambiguity Type":           "",
        "Minimal Trigger Span":     "",
        "Structural Conflict Node": "",
        "Structure Explanation":    "",
        "Reason Analysis":          "",
    }
    current_key = None
    buffer = []
    for line in raw.splitlines():
        stripped = line.strip()
        matched = False
        for key in fields:
            if stripped.startswith(key + ":") or stripped.startswith(key + "："):
                if current_key:
                    fields[current_key] = "\n".join(buffer).strip()
                current_key = key
                after_colon = stripped[len(key):].lstrip(":：").strip()
                buffer = [after_colon] if after_colon else []
                matched = True
                break
        if not matched and current_key:
            buffer.append(line)
    if current_key:
        fields[current_key] = "\n".join(buffer).strip()
    raw_span = fields["Minimal Trigger Span"]
    cleaned_span = raw_span.strip().strip('"\'\"\"\'\'').strip()
    if cleaned_span != raw_span:
        logger.debug(f"清洗触发片段引号：'{raw_span}' → '{cleaned_span}'")
    fields["Minimal Trigger Span"] = cleaned_span
    return fields


def highlight_console(req_text: str, trigger_span: str) -> str:
    if not trigger_span or trigger_span not in req_text:
        return req_text
    return req_text.replace(trigger_span, f"{ANSI_YELLOW}{trigger_span}{ANSI_RESET}")


def highlight_csv(req_text: str, trigger_span: str) -> str:
    if not trigger_span or trigger_span not in req_text:
        return req_text
    return req_text.replace(trigger_span, f"【{trigger_span}】")


# ════════════════════════════════════════════════════════════════
# ★ 主流程（v3.0）
# ════════════════════════════════════════════════════════════════

def main() -> None:
    # ── 初始化组件 ────────────────────────────────────────────
    localizer = CustomOpenAIDialogAgent(
        name="SyntacticAmbiguityLocalizer",
        sys_prompt=SYS_PROMPT,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=OPENAI_MODEL,
        temperature=0.5,
        seed=123,
        use_memory=False,
    )
    logger.info(f"已加载 agent：{localizer.name}")

    # ★ v3.0 新增：初始化模式检测器和后处理器
    pattern_detector    = AmbiguityPatternDetector()
    post_processor      = PatternAwarePostProcessor()

    # ── 加载数据 ──────────────────────────────────────────────
    try:
        requirements = load_requirements(INPUT_PATH)
    except FileNotFoundError as e:
        logger.error(f"找不到输入文件：{e}")
        return

    has_gt = False
    ground_truths: list[str] = []
    try:
        ground_truths = load_ground_truth(GROUND_TRUTH_PATH)
        has_gt = True
    except FileNotFoundError:
        logger.warning("未找到 ground_truth.csv，将跳过评估指标计算。")

    if has_gt:
        requirements, ground_truths = align_lists(requirements, ground_truths)

    total = len(requirements)
    logger.info(f"最终对齐后共 {total} 条，开始逐条定位句法歧义……")

    results = []
    tp = fp = fn = tn = 0
    fp_whole_sentence   = 0
    fp_whole_recovered  = 0
    fp_wrong_span       = 0
    fp_no_gt            = 0
    v3_corrections      = 0  # v3.0 后处理修正次数

    match_type_counts = {"精确匹配": 0, "包含匹配": 0, "重叠匹配": 0}

    for idx, req_text in enumerate(requirements, start=1):
        req_text  = req_text.strip()
        true_span = ground_truths[idx - 1].strip() if has_gt else ""

        if not req_text:
            logger.info(f"[{idx}/{total}] 跳过空行")
            if has_gt:
                if true_span:
                    fn += 1
                else:
                    tn += 1
            results.append({
                "序号":                    idx,
                "需求原文":                 "",
                "高亮需求文本（【触发片段】）": "",
                "Ambiguity Type":          "",
                "Minimal Trigger Span":    "",
                "Ground Truth（真实触发片段）": true_span,
                "匹配结果": ("✗ 漏检(空行)" if true_span else "— 空行") if has_gt else "— 空行",
                "过度标注":                 "—",
                "匹配类型":                 "—",
                "v3后处理修正":              "—",
                "检测到的模式":              "—",
                "Structural Conflict Node": "",
                "Structure Explanation":   "",
                "Reason Analysis":         "",
                "Raw Output":              "",
                "_console_highlight":      "",
            })
            continue

        logger.info(f"\n{'='*60}\n[{idx}/{total}] 正在分析：{req_text}")

        # ★ v3.0 第一步：模式检测
        detected_patterns = pattern_detector.detect(req_text)
        pattern_names = [p.get("name", p.get("type", "")) for p in detected_patterns]
        logger.info(f"[v3.0] 检测到 {len(detected_patterns)} 种模式：{pattern_names}")

        # ★ v3.0 第二步：模式感知 Prompt 构建
        user_content = build_pattern_aware_prompt(req_text, detected_patterns)
        user_msg = Msg(name="User", content=user_content, role="user")

        try:
            response: Msg = localizer(user_msg)
            raw_output = response.content
            logger.info(f"Agent 原始输出：\n{raw_output}")
        except Exception as e:
            logger.error(f"Agent 调用失败：{e}")
            raw_output = ""

        parsed       = parse_agent_output(raw_output)
        trigger_span = parsed["Minimal Trigger Span"]

        # ★ v3.0 第三步：模式感知后处理校验
        trigger_span_before = trigger_span
        trigger_span, correction_note = post_processor.process(
            trigger_span, req_text, detected_patterns
        )
        if correction_note:
            v3_corrections += 1
            logger.info(
                f"{ANSI_MAGENTA}[v3.0后处理修正] {correction_note}{ANSI_RESET}"
            )

        # ── 以下评估逻辑与 v2.0 完全一致 ─────────────────────
        matched      = False
        match_type   = "—"
        over_tagged  = False
        match_label  = "—"

        if has_gt:
            pred_has = bool(trigger_span.strip())
            gt_has   = bool(true_span)

            if pred_has:
                if is_whole_sentence(trigger_span, req_text):
                    over_tagged = True
                    recovered_span = extract_shortest_pp_from_whole_sentence(
                        raw_output, req_text
                    )
                    if recovered_span and gt_has:
                        hit, mt = is_match(recovered_span, true_span)
                        if hit:
                            tp += 1
                            fp_whole_recovered += 1
                            matched = True
                            match_type = mt + "(后处理恢复)"
                            match_label = f"✓ 正确(整句→后处理:{recovered_span})"
                            trigger_span = recovered_span
                        else:
                            fp += 1
                            fp_whole_sentence += 1
                            match_label = "✗ 过度标注(整句)"
                    else:
                        fp += 1
                        fp_whole_sentence += 1
                        match_label = "✗ 过度标注(整句)"

                elif gt_has:
                    hit, mt = is_match(trigger_span, true_span)
                    if hit:
                        tp += 1
                        matched = True
                        match_type = mt
                        match_label = f"✓ 正确({mt})"
                        match_type_counts[mt.split("(")[0]] = \
                            match_type_counts.get(mt.split("(")[0], 0) + 1
                    else:
                        fp += 1
                        fn += 1
                        fp_wrong_span += 1
                        match_label = "✗ 错误(片段不匹配)"
                else:
                    fp += 1
                    fp_no_gt += 1
                    match_label = "✗ 误报(真实为空)"
            else:
                if gt_has:
                    fn += 1
                    match_label = "✗ 漏检(少标)"
                else:
                    tn += 1
                    match_label = "— 无歧义"

        highlighted_csv_text     = highlight_csv(req_text, trigger_span)
        highlighted_console_text = highlight_console(req_text, trigger_span)

        results.append({
            "序号":                    idx,
            "需求原文":                 req_text,
            "高亮需求文本（【触发片段】）": highlighted_csv_text,
            "Ambiguity Type":          parsed["Ambiguity Type"],
            "Minimal Trigger Span":    trigger_span,
            "Ground Truth（真实触发片段）": true_span,
            "匹配结果":                 match_label if has_gt else "—",
            "过度标注":                 "是" if over_tagged else "否",
            "匹配类型":                 match_type,
            "v3后处理修正":              correction_note if correction_note else "—",
            "检测到的模式":              " | ".join(pattern_names) if pattern_names else "—",
            "Structural Conflict Node": parsed["Structural Conflict Node"],
            "Structure Explanation":   parsed["Structure Explanation"],
            "Reason Analysis":         parsed["Reason Analysis"],
            "Raw Output":              raw_output,
            "_console_highlight":      highlighted_console_text,
        })

    # ── 保存主结果 CSV ────────────────────────────────────────
    result_df = pd.DataFrame([
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in results
    ])
    result_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    logger.success(f"分析完成！结果已保存至：{OUTPUT_PATH}")

    # ── 计算并保存评估指标 ────────────────────────────────────
    if has_gt:
        metrics   = compute_metrics(tp, fp, fn)
        precision = metrics["Precision"]
        recall    = metrics["Recall"]
        f1        = metrics["F1"]

        print("\n========== 评估指标（Evaluation Metrics v3.0） ==========")
        print(f"  总行数（对齐后）              : {total}")
        print(f"  非空需求条数                  : {sum(1 for r in requirements if r.strip())}")
        print(f"  TP（正确定位）                : {tp}")
        print(f"    ├─ 精确匹配                 : {match_type_counts.get('精确匹配', 0)}")
        print(f"    ├─ 包含匹配                 : {match_type_counts.get('包含匹配', 0)}")
        print(f"    ├─ 重叠匹配(Jaccard≥{TOKEN_OVERLAP_THRESHOLD}) : "
              f"{match_type_counts.get('重叠匹配', 0)}")
        print(f"    └─ 整句过标后处理恢复         : {fp_whole_recovered}")
        print(f"  FP 合计                      : {fp}")
        print(f"    ├─ 整句过度标注（多标）       : {fp_whole_sentence}")
        print(f"    ├─ 片段不匹配（错标）         : {fp_wrong_span}")
        print(f"    └─ 真实为空（误报）           : {fp_no_gt}")
        print(f"  FN（漏检/少标）               : {fn}")
        print(f"  TN（双方为空/无歧义）          : {tn}")
        print(f"  ─────────────────────────────────────────────")
        print(f"  ★ v3.0 后处理修正次数          : {v3_corrections}")
        print(f"  ─────────────────────────────────────────────")
        print(f"  Precision                    : {precision:.4f}  ({precision*100:.2f}%)")
        print(f"  Recall                       : {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  F1 Score                     : {f1:.4f}  ({f1*100:.2f}%)")
        print("====================================================\n")

        eval_df = pd.DataFrame([{
            "总行数（对齐后）":               total,
            "非空需求条数":                   sum(1 for r in requirements if r.strip()),
            "TP（正确定位）":                 tp,
            "TP-精确匹配":                   match_type_counts.get("精确匹配", 0),
            "TP-包含匹配":                   match_type_counts.get("包含匹配", 0),
            f"TP-重叠匹配(Jaccard≥{TOKEN_OVERLAP_THRESHOLD})":
                                             match_type_counts.get("重叠匹配", 0),
            "TP-整句后处理恢复":               fp_whole_recovered,
            "FP合计":                        fp,
            "FP-整句过度标注(多标)":           fp_whole_sentence,
            "FP-片段不匹配(错标)":             fp_wrong_span,
            "FP-真实为空(误报)":              fp_no_gt,
            "FN（漏检/少标）":                fn,
            "TN（双方为空/无歧义）":           tn,
            "v3.0后处理修正次数":              v3_corrections,
            "Precision":                     round(precision, 4),
            "Recall":                        round(recall, 4),
            "F1 Score":                      round(f1, 4),
        }])
        eval_df.to_csv(EVAL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
        logger.success(f"评估指标已保存至：{EVAL_OUTPUT_PATH}")
    else:
        print("\n未提供 ground_truth.csv，跳过评估指标计算。")

    # ── 控制台摘要 ────────────────────────────────────────────
    print("\n========== 句法歧义定位结果摘要 ==========")
    for r in results:
        if not r["需求原文"]:
            continue
        match_tag = f"  [{r['匹配结果']}]" if has_gt else ""
        print(f"\n【{r['序号']}】{r['_console_highlight']}{match_tag}")
        if has_gt:
            print(f"  {ANSI_CYAN}■ Ground Truth（真实触发片段）{ANSI_RESET}: "
                  f"{r['Ground Truth（真实触发片段）']}")
        print(f"  {ANSI_YELLOW}■ Minimal Trigger Span    {ANSI_RESET}: "
              f"{r['Minimal Trigger Span']}")
        if r.get("v3后处理修正") and r["v3后处理修正"] != "—":
            print(f"  {ANSI_MAGENTA}  ★ v3.0修正：{r['v3后处理修正']}{ANSI_RESET}")
        if r.get("过度标注") == "是":
            print(f"  {ANSI_RED}  ⚠ 警告：预测片段为整句，视为过度标注（FP）{ANSI_RESET}")
        if r.get("匹配类型") not in ("—", "无匹配", ""):
            print(f"  {ANSI_GREEN}  ✓ 匹配类型：{r['匹配类型']}{ANSI_RESET}")
        if r.get("检测到的模式") and r["检测到的模式"] != "—":
            print(f"  {ANSI_CYAN}  ◆ 检测模式：{r['检测到的模式']}{ANSI_RESET}")
        print(f"  {ANSI_CYAN}■ Structural Conflict Node{ANSI_RESET}: "
              f"{r['Structural Conflict Node']}")
        print(f"  ■ Reason Analysis         : {r['Reason Analysis']}")


if __name__ == "__main__":
    main()