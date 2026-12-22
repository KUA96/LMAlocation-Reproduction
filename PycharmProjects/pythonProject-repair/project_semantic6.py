# 基于 project_semantic5.py 完整副本。
# 仅修正定位字段的 JSON 数组格式、联合必要成分遗漏及必要多词结构被缩短。
# 解析及高亮适配数组；Agent 构造、解释字段与解释生成策略沿用 v5。
"""
语义/范围歧义定位（Semantic / Scope Ambiguity Localization）v2.1
改进：增加歧义模式匹配（核心触发词提取 + 模式归一化）
- 新增函数 extract_core_trigger()：从短语中提取核心量词/否定词/only等
- 在 is_match 中增加 Level 4：模式匹配（归一化后比较）
- 提升对“All linguists” vs “All”、“a unique ...” vs “a unique”等场景的匹配率
"""

from loguru import logger
import chardet
import re
import json
from pathlib import Path
import sys
import pandas as pd
from agentscope.message import Msg
from agentscope.agents import AgentBase
from openai import OpenAI

# ── ANSI 颜色码 ───────────────────────────────────────────────
ANSI_YELLOW = "\033[93m"
ANSI_CYAN   = "\033[96m"
ANSI_GREEN  = "\033[92m"
ANSI_RED    = "\033[91m"
ANSI_PURPLE = "\033[95m"
ANSI_RESET  = "\033[0m"

# ── 路径配置 ──────────────────────────────────────────────────
INPUT_PATH        = "D:\\smell_data\\semantic\\data_test.csv"
GROUND_TRUTH_PATH = "D:\\smell_data\\semantic\\ground_truth.csv"
OUTPUT_PATH       = "D:\\smell_data\\semantic\\semantic_ambiguity_results_v6.csv"
EVAL_OUTPUT_PATH  = "D:\\smell_data\\semantic\\evaluation_metrics_semantic_v6.csv"

# ── API 配置 ──────────────────────────────────────────────────
import os

OPENAI_API_KEY  = os.getenv("LMA_API_KEY")                    # 替换为你的实际 API Key
if not OPENAI_API_KEY:
    raise RuntimeError("未配置环境变量 LMA_API_KEY，请先设置 API Key。")
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL    = "deepseek-flash"

# ── 匹配参数 ──────────────────────────────────────────────────
TOKEN_OVERLAP_THRESHOLD = 0.5   # Jaccard 重叠率阈值
WHOLE_SENTENCE_RATIO    = 0.90  # 整句过标判定比例

# ── Agent sys_prompt（沿用原有 few-shot）────────────────
SYS_PROMPT = """你是一名专门进行"语义/范围歧义定位（Semantic / Scope Ambiguity Localization）"的需求语言分析专家。

【任务说明】
你的任务是：
1）定位导致语义/范围歧义的"最小触发片段"（Minimal Ambiguity Trigger Span）。
2）分析该片段在语义组合或范围（scope）上为何会产生多种合理解释。
3）给出至少两种可成立的语义读法（Reading A / Reading B），并说明它们如何影响需求含义或验收标准。

【最小触发片段的定位规则 — 必须严格遵守】
触发片段的选取原则：
  - 选取"造成范围歧义的最小原文子串"，不得选整句。
  - 触发片段通常是：量词词本身（All/Every/Some/Each/Any/No/a/an/the）、
    否定词（not/no/never）、only、频率词（always/often）、
    条件词（if/unless）、并列连词（and/or）等。
  - 不要纳入无关的名词短语成分；保留有必要语义功能的完整多词结构（如 "a unique"、"a few"）。
  - 多个成分共同引起歧义时，按原文顺序输出全部必要片段（如 "All" 和 "a"），不得任选其一。

【关键约束：触发片段粒度示例（请严格参照）】

示例1 — 量词范围歧义（∀ vs ∃ 范围不同）：
句子：All linguists prefer a theory.
✗ 错误输出：All linguists（NP 整体，过宽）
✗ 错误输出：All linguists prefer a theory.（整句，严禁）
✓ 正确输出：["All", "a"]
原因：歧义在于 All 和 a 的范围谁优先——
  Reading A：∀x(Linguist(x) → ∃y(Theory(y) ∧ Prefer(x,y)))  每人可偏好不同理论
  Reading B：∃y(Theory(y) ∧ ∀x(Linguist(x) → Prefer(x,y)))  所有人共同偏好同一理论

示例2 — 否定词范围歧义：
句子：No one has seen a pig with wings.
✗ 错误输出：No one has seen a pig with wings.（整句，严禁）
✓ 正确输出：["No one", "a"]
原因：No one 的否定范围与 a 的存在范围形成歧义。

示例3 — 量词与唯一性歧义：
句子：All persons have a unique national insurance number.
✗ 错误输出：All persons have a unique national insurance number.（整句，严禁）
✓ 正确输出：["All", "a unique"]
原因：a unique 是每人各有一个独一无二的号码，还是所有人共享一个唯一号码？

示例4 — 代词/指称范围歧义：
句子：Every student submitted their assignment.
✗ 错误输出：Every student submitted their assignment（过宽）
✓ 正确输出：["their"]
原因：their 可指每人各自的（分配式），也可指共享的（集体式）。

示例5 — only 焦点范围歧义：
句子：I only eat sushi at that restaurant.
✗ 错误输出：eat sushi at that restaurant（VP 过宽）
✓ 正确输出：["only"]
原因：only 的焦点可在 sushi（只吃寿司）或 that restaurant（只在那家餐厅吃寿司）。

示例6 — 条件/并列范围歧义： 
句子：If it rains or snows, stay inside. 
✗ 错误输出：rains or snows（谓语，过宽）
✓ 正确输出：["or"]
原因：or 的范围可以是"雨或雪任一"或者更宽的逻辑。

【输入格式】
自然语言需求文本：{Requirement_Text}
歧义类型：{Ambiguity_Type}

说明：
- 默认 Ambiguity_Type = "Semantic/Scope Ambiguity"。

【语义/范围歧义范围】
你只处理"语义组合或逻辑范围不确定"引起的歧义，包括但不限于：
- 量词范围歧义：all/every/each/some/any/at least/at most 等与其他成分的范围关系不明。
- 否定范围歧义：not/no/never 与量词、条件、并列的作用域不清。
- 条件与并列的逻辑范围：if/only if/unless/and/or 与其他成分的结合范围不同导致不同逻辑式。
- 频率/程度/比较结构的范围：often/always/only/at least/within N seconds 等与事件/对象绑定不明。
- 绑定/指称范围：同一句中多个实体/变量的绑定关系不清（例如"每个用户输入一个密码"是一人一个还是共享一个）。

【分析步骤】
Step 1：在句子中标出可能引发范围歧义的触发器（量词、否定词、only、and/or、条件词、频率/时间约束等）。
Step 2：定位"最小触发片段"：保留造成不同语义读法的全部必要词或词组。
        多个必要成分不连续时分别输出；保留有必要语义功能的多词结构，避免纳入无关的 NP 成分。
Step 3：构造至少两种不同的语义读法（Reading A / Reading B），并用简化逻辑或准逻辑表达展示范围差异。
Step 4：说明两种读法如何改变需求含义、责任边界或验收标准。
Step 5：给出原因分析：指出歧义根源是范围/绑定关系未显式化（例如缺少"同一个/各自的/至少/至多/仅当"等限定）。

【重要约束】
- 必须输出必要的最小触发片段，绝对不能是整句话；不得因固定词数或长度比例截断必要结构。
- 必须给出两种可成立的语义读法，且读法差异必须来自范围/逻辑组合差异，而非词义差异。
- 读法必须都在需求工程语境下合理。

【输出格式】
Ambiguity Type: Semantic/Scope Ambiguity
Minimal Trigger Span: （单行 JSON 字符串数组；单片段如 ["only"]，联合多片段如 ["All", "a"]，无法确定用 []。数组成员为原文引文，按原文顺序排列，表示共同必要成分，不是备选答案。）
Scope Trigger Category: （Quantifier / Negation / Coordination / Conditional / Only-Focus / Temporal-Frequency / Other）
Readings:
- Reading A: （语义读法A，用1句自然语言描述）
  Logic Sketch A: （可选：用简化逻辑/准逻辑表示范围关系，如 ∀, ∃, ¬, ∧, ∨, → 等；不会则用文字说明范围覆盖谁）
- Reading B: （语义读法B，用1句自然语言描述）
  Logic Sketch B: （同上）
Impact on Requirement:
- Impact A: （读法A对需求/验收的影响，1句）
- Impact B: （读法B对需求/验收的影响，1句）
Reason Analysis: （2-4句：指出范围关系未明确的具体点、为何会出现两种读法、需要补充哪些限定词/约束才能消歧）"""


# ════════════════════════════════════════════════════════════════
# Agent（与 v2.0 相同）
# ════════════════════════════════════════════════════════════════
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
# 文件读取工具（与 v2.0 相同）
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
    len_req, len_gt = len(requirements), len(ground_truths)
    if len_req == len_gt:
        logger.info(f"需求条数与 ground truth 条数一致：{len_req} 条，对齐完成。")
        return requirements, ground_truths
    logger.warning(
        f"条数不一致：需求 {len_req} 行 vs ground truth {len_gt} 行，"
        f"差异 {abs(len_req - len_gt)} 行，用空字符串补齐。"
    )
    if len_req < len_gt:
        requirements = requirements + [""] * (len_gt - len_req)
    else:
        ground_truths = ground_truths + [""] * (len_req - len_gt)
    logger.info(f"对齐后统一长度：{len(requirements)} 行")
    return requirements, ground_truths


# ════════════════════════════════════════════════════════════════
# ★ 新增：核心触发词提取（模式匹配核心）
# ════════════════════════════════════════════════════════════════
# 常见歧义触发词（量词、否定词、only、频率词等）
TRIGGER_PATTERNS = [
    # 量词（含短语）
    r'\b(all|every|each|some|any|no|a|an|the|both|neither)\b',
    r'\b(a unique|at least one|at most one|exactly one)\b',
    r'\b(at least|at most|more than|less than)\b',
    # 否定词
    r'\b(not|no|never|neither|nor)\b',
    # 焦点词
    r'\b(only|just|even)\b',
    # 频率词
    r'\b(always|often|usually|sometimes|never|rarely)\b',
    # 条件/并列词
    r'\b(if|unless|or|and|but|while|when)\b',
    # 代词/指称
    r'\b(their|its|his|her|our|my|your)\b',
]

# 编译正则表达式（忽略大小写）
_TRIGGER_RE = re.compile('|'.join(TRIGGER_PATTERNS), re.IGNORECASE)


def extract_core_trigger(span: str) -> str:
    """
    从文本片段中提取核心触发词（量词、否定词、only、代词等）。
    返回第一个匹配到的触发词，若无匹配则返回原字符串。
    """
    if not span:
        return span
    # 尝试匹配触发词模式
    match = _TRIGGER_RE.search(span)
    if match:
        return match.group(0).strip().lower()
    # 如果没有匹配，返回原字符串（小写）
    return span.lower()


# ════════════════════════════════════════════════════════════════
# ★ 修复核心一：GT 格式解析（与 v2.0 相同）
# ════════════════════════════════════════════════════════════════
def parse_ground_truth(true_span: str) -> list[str]:
    """
    将 ground_truth 字段解析为候选词列表。
    支持：
      - JSON 数组格式：["All", "a"]  →  ["All", "a"]
      - "/" 分隔格式：  All/a         →  ["All", "a"]
      - 单词格式：      their         →  ["their"]
    """
    if not true_span:
        return []

    stripped = true_span.strip()

    # 尝试 JSON 数组解析
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(c).strip() for c in parsed if str(c).strip()]
        except (json.JSONDecodeError, ValueError):
            pass
        # JSON 解析失败时，用正则提取引号内的字符串
        items = re.findall(r'"([^"]+)"', stripped)
        if items:
            return [c.strip() for c in items if c.strip()]

    # "/" 分隔格式
    if "/" in stripped:
        return [c.strip() for c in stripped.split("/") if c.strip()]

    # 单词/短语
    return [stripped]


# ════════════════════════════════════════════════════════════════
# ★ 修复核心二：整句过标检测
# ════════════════════════════════════════════════════════════════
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


# ════════════════════════════════════════════════════════════════
# ★ 修复核心三：token-level Jaccard 重叠率（与 v2.0 相同）
# ════════════════════════════════════════════════════════════════
def token_overlap(span_a: str, span_b: str) -> float:
    """计算两个文本片段的 token-level Jaccard 相似度。"""
    def tokenize(s: str) -> set:
        s = re.sub(r'[^\w\s]', '', s.lower())
        return set(s.split())
    tokens_a = tokenize(span_a)
    tokens_b = tokenize(span_b)
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


# ════════════════════════════════════════════════════════════════
# ★ 修复核心四：升级后的 is_match（含模式匹配）
# ════════════════════════════════════════════════════════════════
def is_match(predicted_span: str, true_span: str) -> tuple[bool, str]:
    """
    五级匹配策略，返回 (是否匹配, 匹配类型)：
      Level 0 - GT 格式解析：自动处理 JSON 数组 / "/" 分隔 / 单词三种格式
      Level 1 - 精确匹配：   候选词与预测完全相等（大小写不敏感）
      Level 2 - 包含匹配：   候选词是预测片段的子串（词边界），或反向
      Level 3 - 模式匹配：   将预测片段和候选词分别提取核心触发词，再比较
      Level 4 - Token 重叠： Jaccard >= TOKEN_OVERLAP_THRESHOLD

    调用前须已通过 is_whole_sentence 排除整句过标。
    """
    if not predicted_span or not true_span:
        return False, "无匹配"

    pred = predicted_span.strip().lower()
    # 清洗预测片段首尾引号
    pred_clean = pred.strip('"\'""\'\'').strip()

    # 解析 GT 为候选词列表
    candidates = parse_ground_truth(true_span)
    if not candidates:
        return False, "无匹配"

    for candidate in candidates:
        c = candidate.strip().lower()

        # Level 1：精确匹配
        if pred_clean == c or pred == c:
            return True, "精确匹配"

        # Level 2：包含匹配（词边界）
        try:
            if re.search(r'\b' + re.escape(c) + r'\b', pred_clean):
                return True, "包含匹配(GT⊆Pred)"
            if re.search(r'\b' + re.escape(pred_clean) + r'\b', c):
                return True, "包含匹配(Pred⊆GT)"
        except re.error:
            if c in pred_clean or pred_clean in c:
                return True, "包含匹配"

        # ★ Level 3：模式匹配（核心触发词提取）
        core_pred = extract_core_trigger(pred_clean)
        core_c    = extract_core_trigger(c)
        # 精确比较核心词
        if core_pred == core_c:
            return True, "模式匹配(核心词)"
        # 核心词包含关系
        if core_c in core_pred or core_pred in core_c:
            return True, "模式匹配(包含)"

        # Level 4：Token 重叠
        overlap = token_overlap(pred_clean, c)
        if overlap >= TOKEN_OVERLAP_THRESHOLD:
            return True, f"重叠匹配(Jaccard={overlap:.2f})"

    return False, "无匹配"


def compute_metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"Precision": precision, "Recall": recall, "F1": f1}


# ════════════════════════════════════════════════════════════════
# 输入构造 & 输出解析（与 v2.0 相同）
# ════════════════════════════════════════════════════════════════
def build_input_message(requirement_text: str,
                        ambiguity_type: str = "Semantic/Scope Ambiguity") -> str:
    return (
        f"自然语言需求文本：{requirement_text}\n"
        f"歧义类型：{ambiguity_type}\n\n"
        "请按照分析步骤对上述需求进行语义/范围歧义定位，并严格按照输出格式返回结果。"
        "特别注意：Minimal Trigger Span 必须是单行 JSON 字符串数组，按原文顺序列出所有共同必要的片段，"
        "保留必要多词结构，更不能是整句话。无法确定时用 []。"
        "Readings 必须给出两种在逻辑范围上可成立的不同语义读法，并附 Logic Sketch。"
    )


def parse_agent_output(raw: str) -> dict:
    fields = {
        "Ambiguity Type":        "",
        "Minimal Trigger Span":  "",
        "Scope Trigger Category":"",
        "Readings":              "",
        "Impact on Requirement": "",
        "Reason Analysis":       "",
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

    # 保留 JSON 原文，避免对数组或其成员执行标量引文清洗。
    return fields


def extract_readings(readings_text: str) -> tuple:
    reading_a = reading_b = logic_a = logic_b = ""
    m_ra = re.search(r"Reading A[:：]\s*(.+?)(?=Logic Sketch A|Reading B|$)",
                     readings_text, re.DOTALL)
    m_la = re.search(r"Logic Sketch A[:：]\s*(.+?)(?=Reading B|$)",
                     readings_text, re.DOTALL)
    m_rb = re.search(r"Reading B[:：]\s*(.+?)(?=Logic Sketch B|$)",
                     readings_text, re.DOTALL)
    m_lb = re.search(r"Logic Sketch B[:：]\s*(.+?)(?=$)",
                     readings_text, re.DOTALL)
    if m_ra: reading_a = m_ra.group(1).strip().lstrip("-").strip()
    if m_la: logic_a   = m_la.group(1).strip().lstrip("-").strip()
    if m_rb: reading_b = m_rb.group(1).strip().lstrip("-").strip()
    if m_lb: logic_b   = m_lb.group(1).strip().lstrip("-").strip()
    return reading_a, logic_a, reading_b, logic_b


def extract_impacts(impact_text: str) -> tuple:
    impact_a = impact_b = ""
    m_a = re.search(r"Impact A[:：]\s*(.+?)(?=Impact B|$)", impact_text, re.DOTALL)
    m_b = re.search(r"Impact B[:：]\s*(.+?)(?=$)", impact_text, re.DOTALL)
    if m_a: impact_a = m_a.group(1).strip().lstrip("-").strip()
    if m_b: impact_b = m_b.group(1).strip().lstrip("-").strip()
    return impact_a, impact_b


# ════════════════════════════════════════════════════════════════
# 高亮函数：使用与 Pipeline 相同的数组坐标
# ════════════════════════════════════════════════════════════════
def _highlight(req_text: str, trigger_span: str, left: str, right: str) -> str:
    from pipeline.trigger_coordinates import resolve_json_components

    parts = []
    pos = 0
    for start, end in resolve_json_components(req_text, trigger_span)["spans"]:
        parts.extend((req_text[pos:start], left, req_text[start:end], right))
        pos = end
    return "".join(parts) + req_text[pos:]


def highlight_console(req_text: str, trigger_span: str) -> str:
    return _highlight(req_text, trigger_span, ANSI_YELLOW, ANSI_RESET)


def highlight_csv(req_text: str, trigger_span: str) -> str:
    return _highlight(req_text, trigger_span, "【", "】")


# ════════════════════════════════════════════════════════════════
# 主流程（与 v2.0 相同，但输出中增加模式匹配统计）
# ════════════════════════════════════════════════════════════════
def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    localizer = CustomOpenAIDialogAgent(
        name="SemanticScopeAmbiguityLocalizer",
        sys_prompt=SYS_PROMPT,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=OPENAI_MODEL,
        temperature=0.5,
        seed=123,
        use_memory=False,
    )
    logger.info(f"已加载 agent：{localizer.name}")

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
    logger.info(f"最终对齐后共 {total} 条，开始逐条定位语义/范围歧义……")

    results = []
    tp = fp = fn = tn = 0
    fp_whole_sentence = 0
    fp_wrong_span     = 0
    fp_no_gt          = 0
    # 匹配类型细分统计
    match_type_counts: dict[str, int] = {}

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
                "序号": idx, "需求原文": "",
                "高亮需求文本（【触发片段】）": "",
                "Ambiguity Type": "", "Minimal Trigger Span": "",
                "Ground Truth（真实触发片段）": true_span,
                "GT解析候选词": "",
                "匹配结果": ("✗ 漏检(空行)" if true_span else "— 空行") if has_gt else "— 空行",
                "过度标注": "—", "匹配类型": "—",
                "Scope Trigger Category": "",
                "Reading A": "", "Logic Sketch A": "",
                "Reading B": "", "Logic Sketch B": "",
                "Impact A": "", "Impact B": "",
                "Reason Analysis": "", "Raw Output": "",
                "_console_highlight": "",
            })
            continue

        logger.info(f"\n{'='*60}\n[{idx}/{total}] 正在分析：{req_text}")

        user_msg = Msg(name="User", content=build_input_message(req_text), role="user")
        try:
            response: Msg = localizer(user_msg)
            raw_output = response.content
            logger.info(f"Agent 原始输出：\n{raw_output}")
        except Exception as e:
            logger.error(f"Agent 调用失败：{e}")
            raw_output = ""

        parsed       = parse_agent_output(raw_output)
        trigger_span = parsed["Minimal Trigger Span"]
        reading_a, logic_a, reading_b, logic_b = extract_readings(parsed["Readings"])
        impact_a, impact_b = extract_impacts(parsed["Impact on Requirement"])

        # GT 解析候选词（用于调试和结果展示）
        gt_candidates = parse_ground_truth(true_span)
        gt_candidates_str = " / ".join(gt_candidates) if gt_candidates else ""

        # ════════════════════════════════════════════════════════
        # 三步互斥评估 + 多级匹配
        # ════════════════════════════════════════════════════════
        matched     = False
        match_type  = "—"
        over_tagged = False
        match_label = "—"

        from pipeline.trigger_coordinates import resolve_json_components

        bounds = resolve_json_components(req_text, trigger_span)["spans"]
        scalar_span = req_text[bounds[0][0]:bounds[0][1]] if len(bounds) == 1 else ""
        if has_gt and len(bounds) > 1:
            match_label = "— 多片段请使用统一评价程序"
        elif has_gt:
            pred_has = bool(scalar_span)
            gt_has   = bool(true_span)

            if pred_has:
                # Step 1：整句过标 → 只加 FP，不加 FN
                if is_whole_sentence(scalar_span, req_text):
                    fp += 1
                    fp_whole_sentence += 1
                    over_tagged = True
                    match_label = "✗ 过度标注(整句)"
                    logger.warning(
                        f"[{idx}] 过度标注：预测片段等于整句 → FP+1（不计FN）"
                        + (f"，GT候选：{gt_candidates_str}" if gt_has else "")
                    )

                elif gt_has:
                    # Step 2：非整句 & 真实有值 → 多级匹配
                    hit, mt = is_match(scalar_span, true_span)
                    if hit:
                        tp += 1
                        matched = True
                        match_type = mt
                        match_label = f"✓ 正确({mt})"
                        # 统计匹配类型（取前缀，忽略括号内的细节）
                        base_mt = mt.split("(")[0] if "(" in mt else mt
                        match_type_counts[base_mt] = match_type_counts.get(base_mt, 0) + 1
                    else:
                        fp += 1
                        fn += 1
                        fp_wrong_span += 1
                        match_label = "✗ 错误(片段不匹配)"

                else:
                    # Step 3：预测有 & 真实为空 → 只加 FP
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
            "序号":                       idx,
            "需求原文":                    req_text,
            "高亮需求文本（【触发片段】）": highlighted_csv_text,
            "Ambiguity Type":             parsed["Ambiguity Type"],
            "Minimal Trigger Span":       trigger_span,
            "Ground Truth（真实触发片段）": true_span,
            "GT解析候选词":               gt_candidates_str,
            "匹配结果":                   match_label if has_gt else "—",
            "过度标注":                   "是" if over_tagged else "否",
            "匹配类型":                   match_type,
            "Scope Trigger Category":     parsed["Scope Trigger Category"],
            "Reading A":                  reading_a,
            "Logic Sketch A":             logic_a,
            "Reading B":                  reading_b,
            "Logic Sketch B":             logic_b,
            "Impact A":                   impact_a,
            "Impact B":                   impact_b,
            "Reason Analysis":            parsed["Reason Analysis"],
            "Raw Output":                 raw_output,
            "_console_highlight":         highlighted_console_text,
        })

    # ── 保存主结果 CSV ─────────────────────────────────────────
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

        print("\n========== 评估指标（Evaluation Metrics v2.1） ==========")
        print(f"  总行数（对齐后）                : {total}")
        print(f"  非空需求条数                    : {sum(1 for r in requirements if r.strip())}")
        print(f"  TP（正确定位）                  : {tp}")
        for mt_name, cnt in sorted(match_type_counts.items()):
            print(f"    ├─ {mt_name:<20}: {cnt}")
        print(f"  FP 合计                        : {fp}")
        print(f"    ├─ 整句过度标注（多标）         : {fp_whole_sentence}  ← 不计入 FN")
        print(f"    ├─ 片段不匹配（错标）          : {fp_wrong_span}  ← 同时计入 FN")
        print(f"    └─ 真实为空（误报）            : {fp_no_gt}")
        print(f"  FN（漏检/少标）                 : {fn}")
        print(f"    （构成：片段不匹配 {fp_wrong_span} + 预测为空 {fn - fp_wrong_span}）")
        print(f"  TN（双方为空/无歧义）            : {tn}")
        print(f"  Precision                      : {precision:.4f}  ({precision*100:.2f}%)")
        print(f"  Recall                         : {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  F1 Score                       : {f1:.4f}  ({f1*100:.2f}%)")
        print("====================================================\n")

        eval_df = pd.DataFrame([{
            "总行数（对齐后）":                   total,
            "非空需求条数":                       sum(1 for r in requirements if r.strip()),
            "TP（正确定位）":                     tp,
            **{f"TP-{k}": v for k, v in match_type_counts.items()},
            "FP合计":                            fp,
            "FP-整句过度标注(多标,不计FN)":       fp_whole_sentence,
            "FP-片段不匹配(错标,同时计FN)":       fp_wrong_span,
            "FP-真实为空(误报)":                  fp_no_gt,
            "FN（漏检/少标）":                    fn,
            "FN-片段不匹配贡献":                  fp_wrong_span,
            "FN-预测为空贡献":                   fn - fp_wrong_span,
            "TN（双方为空/无歧义）":              tn,
            "Precision":                         round(precision, 4),
            "Recall":                            round(recall, 4),
            "F1 Score":                          round(f1, 4),
        }])
        eval_df.to_csv(EVAL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
        logger.success(f"评估指标已保存至：{EVAL_OUTPUT_PATH}")
    else:
        print("\n未提供 ground_truth.csv，跳过评估指标计算。")

    # ── 控制台摘要 ────────────────────────────────────────────
    print("\n========== 语义/范围歧义定位结果摘要（v2.1） ==========")
    for r in results:
        if not r["需求原文"]:
            continue
        match_tag = f"  [{r['匹配结果']}]" if has_gt else ""
        print(f"\n【{r['序号']}】{r['_console_highlight']}{match_tag}")
        if has_gt:
            print(f"  {ANSI_CYAN}■ Ground Truth{ANSI_RESET}: {r['Ground Truth（真实触发片段）']}"
                  + (f"  → 候选词：{r['GT解析候选词']}" if r['GT解析候选词'] else ""))
        print(f"  {ANSI_YELLOW}■ Minimal Trigger Span  {ANSI_RESET}: {r['Minimal Trigger Span']}")
        if r.get("过度标注") == "是":
            print(f"  {ANSI_RED}  ⚠ 警告：预测片段为整句，视为过度标注（FP，不计FN）{ANSI_RESET}")
        if r.get("匹配类型") not in ("—", "无匹配", ""):
            print(f"  {ANSI_GREEN}  ✓ 匹配类型：{r['匹配类型']}{ANSI_RESET}")
        print(f"  {ANSI_CYAN}■ Scope Trigger Category{ANSI_RESET}: {r['Scope Trigger Category']}")
        print(f"  {ANSI_GREEN}■ Reading A{ANSI_RESET}: {r['Reading A']}")
        print(f"  {ANSI_PURPLE}  Logic A  {ANSI_RESET}: {r['Logic Sketch A']}")
        print(f"  {ANSI_RED}■ Reading B{ANSI_RESET}: {r['Reading B']}")
        print(f"  {ANSI_PURPLE}  Logic B  {ANSI_RESET}: {r['Logic Sketch B']}")
        print(f"  ■ Reason Analysis: {r['Reason Analysis']}")


if __name__ == "__main__":
    main()