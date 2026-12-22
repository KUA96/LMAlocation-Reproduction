"""
语法歧义定位（Grammar/Pattern Ambiguity Localization）v2
=========================================================
改进说明：增加模式匹配轨道（Pattern-based Matching）
- 对预测片段和真实片段进行语法规范化（统一 be 动词形式、去标点、转小写）
- 当文本匹配失败时，尝试规范化匹配，若成功则仍计为 TP
- 新增“命中轨道”字段，区分文本匹配 / 模式匹配
- 强化 Prompt，细化触发片段填写规则

核心修复说明（同 v1）：
三步互斥判断——
  Step1: 整句过标 → FP only（不计 FN）
  Step2: 预测有 & GT有 & 非整句 → 双轨匹配 → TP / (FP+FN)
  Step3: 其余情况 → FP 或 FN 或 TN
"""

from loguru import logger
import chardet
import re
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
INPUT_PATH        = "D:\\smell_data\\syntax\\data_test.csv"
GROUND_TRUTH_PATH = "D:\\smell_data\\syntax\\ground_truth.csv"
OUTPUT_PATH       = "D:\\smell_data\\syntax\\syntax_ambiguity_results_v2.csv"
EVAL_OUTPUT_PATH  = "D:\\smell_data\\syntax\\evaluation_metrics_v2.csv"

# ── API 配置 ──────────────────────────────────────────────────
import os

OPENAI_API_KEY  = os.getenv("LMA_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("未配置环境变量 LMA_API_KEY，请先设置 API Key。")
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL    = "deepseek-flash"

# ── ★ 改进：强化 Prompt，细化触发片段填写规则 ─────────────────
SYS_PROMPT = """你是一名专门进行「语法歧义定位（Syntax Ambiguity Localization）」的需求语言分析专家。

【任务说明】
给定一条自然语言需求文本，你需要：
1）定位导致语法歧义的「最小触发片段」（Minimal Ambiguity Trigger Span）。
2）说明该片段为何在语法结构层面产生两种可接受的解读。
3）给出 Pattern A 和 Pattern B 两种解读，以及对需求的不同影响。

【最小触发片段的定位规则 — 必须严格遵守】
触发片段的选取原则：
  - 选取「造成歧义的最小原文子串」，不得选整句。
  - 根据歧义类型，触发片段的典型形式如下：

  ① Passive-Agency（被动施事不清）：
     触发片段 = 被动态谓语动词短语，例如：
     「Logs must be reviewed.」→ 触发片段：be reviewed
     「Student records should be documented.」→ 触发片段：be documented
     「Two players are assigned to each team.」→ 触发片段：are assigned
     「The files are being processed.」→ 触发片段：are being processed
     ✗ 错误示例：不要选「Student records」「Two players」等名词短语

  ② Modifier-Target（修饰指向不清）：
     触发片段 = 有歧义的修饰语或其修饰目标，例如：
     「documented student records」→ 触发片段：documented
     「One house on streets is decorated with red balloons.」→ 触发片段：is decorated

  ③ Noun-Compound-Boundary（名词串边界不清）：
     触发片段 = 整个有歧义的名词复合短语，例如：
     「user account management policy」→ 触发片段：user account management policy

  ④ Phrase-Boundary / Ellipsis（短语边界/省略）：
     触发片段 = 产生附着歧义的介词短语或省略部分，例如：
     「A hat is always worn and an umbrella is carried when it's sunny.」→ 触发片段：is worn

【分析步骤】
Step 1：判断歧义类型（Passive-Agency / Modifier-Target / Noun-Compound-Boundary / Phrase-Boundary / Ellipsis-Completion / Other）。
Step 2：按上述规则定位最小触发片段（原文子串，通常 2-5 词）。
Step 3：给出两种语法模式解读（Pattern A / B），用分组/箭头表示结构差异。
Step 4：说明两种模式对需求含义或验收标准的不同影响。
Step 5：原因分析（2-3 句）：指出歧义根源，说明需要添加什么语法标记才能消歧。

【few-shot 示例 — 请严格参照此格式】

示例1：
输入：Student records should be documented.
歧义类型：Syntax Ambiguity

Ambiguity Type: Syntax Ambiguity
Minimal Trigger Span: be documented
Syntax Ambiguity Category: Passive-Agency
Pattern Readings:
- Pattern A: 由学校行政人员归档学生记录。
  Grouping/Mapping A: [admin staff] -> [be documented] -> [student records]
- Pattern B: 由教师或系统自动记录学生信息。
  Grouping/Mapping B: [teacher/system] -> [be documented] -> [student records]
Impact on Requirement:
- Impact A: 验收时需确认行政端是否有归档操作记录。
- Impact B: 验收时需确认教学端或系统是否自动生成记录。
Reason Analysis: 被动结构「be documented」省略了施事者（by whom），导致责任主体不明。需补充「by [role]」短语或改为主动句才能消歧。

示例2：
输入：Two players are assigned to each team.
歧义类型：Syntax Ambiguity

Ambiguity Type: Syntax Ambiguity
Minimal Trigger Span: are assigned
Syntax Ambiguity Category: Passive-Agency
Pattern Readings:
- Pattern A: 由赛事组委会将两名球员分配至每支队伍。
  Grouping/Mapping A: [committee] -> [are assigned] -> [two players] -> [each team]
- Pattern B: 每支队伍自行选入两名球员。
  Grouping/Mapping B: [each team] -> selects -> [two players]
Impact on Requirement:
- Impact A: 分配责任在组委会，需设计分配模块。
- Impact B: 各队自选，需设计队伍选人流程。
Reason Analysis: 被动态「are assigned」未指明施事者，导致分配责任归属不清。应补充「by [agent]」或改为主动句。

示例3：
输入：One apple is placed in the basket for each child.
歧义类型：Syntax Ambiguity

Ambiguity Type: Syntax Ambiguity
Minimal Trigger Span: is placed
Syntax Ambiguity Category: Passive-Agency
Pattern Readings:
- Pattern A: 由工作人员为每个孩子在篮子里放一个苹果。
  Grouping/Mapping A: [staff] -> [is placed] -> [one apple] -> [for each child]
- Pattern B: 苹果自动/被动地进入篮子，归属每个孩子。
  Grouping/Mapping B: [apple] -> [is placed passively] -> [basket] -> [each child]
Impact on Requirement:
- Impact A: 需明确由谁执行放置操作。
- Impact B: 需说明苹果进入篮子的自动化机制。
Reason Analysis: 被动结构「is placed」无施事者，责任主体不明。需补充 by-短语或主动句形式。

【输出格式（每次严格按此格式输出，不得增删字段）】
Ambiguity Type: Syntax Ambiguity
Minimal Trigger Span: <原文中的最小触发片段，2-5词，不得为整句>
Syntax Ambiguity Category: <Passive-Agency | Modifier-Target | Noun-Compound-Boundary | Phrase-Boundary | Ellipsis-Completion | Other>
Pattern Readings:
- Pattern A: <语法模式A描述>
  Grouping/Mapping A: <结构表示>
- Pattern B: <语法模式B描述>
  Grouping/Mapping B: <结构表示>
Impact on Requirement:
- Impact A: <模式A的需求影响>
- Impact B: <模式B的需求影响>
Reason Analysis: <2-3句，指出歧义根源和消歧方法>"""


# ════════════════════════════════════════════════════════════════
# Agent（与 v1 相同）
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
# 文件读取工具（与 v1 相同）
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


def align_lists(
    requirements: list[str], ground_truths: list[str]
) -> tuple[list[str], list[str]]:
    len_req = len(requirements)
    len_gt  = len(ground_truths)
    if len_req == len_gt:
        logger.info(f"需求条数与 ground truth 条数一致：{len_req} 条，对齐完成。")
        return requirements, ground_truths
    logger.warning(
        f"条数不一致：需求 {len_req} 行 vs ground truth {len_gt} 行，"
        f"差异 {abs(len_req - len_gt)} 行，用空字符串补齐较短的一方。"
    )
    if len_req < len_gt:
        requirements = requirements + [""] * (len_gt - len_req)
    else:
        ground_truths = ground_truths + [""] * (len_req - len_gt)
    logger.info(f"对齐后统一长度：{len(requirements)} 行")
    return requirements, ground_truths


# ════════════════════════════════════════════════════════════════
# ★ 新增：语法规范化匹配（模式匹配轨道）
# ════════════════════════════════════════════════════════════════
def normalise_span(text: str) -> str:
    """去除首尾引号/标点，转小写，压缩空白。"""
    if not text:
        return ""
    t = text.strip()
    # 去除首尾的各种引号和标点
    t = re.sub(r'^[\'"「」【】《》\*\*\s]+', '', t)
    t = re.sub(r'[\'"「」【】《》\*\*\s]+$', '', t)
    t = t.lower()
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def normalise_syntax_span(text: str) -> str:
    """
    语法规范化：先进行基本规范化，再将 be 动词统一为 "be"
    用于匹配被动结构的不同时态/人称。
    """
    if not text:
        return ""
    norm = normalise_span(text)
    # 将各种 be 动词形式替换为 "be"
    norm = re.sub(r'\b(am|is|are|was|were|be|been)\b', 'be', norm)
    return norm


def is_whole_sentence(predicted_span: str, req_text: str) -> bool:
    """检测预测片段是否等于整句（整句过标 → FP only）。"""
    if not predicted_span or not req_text:
        return False
    clean_pred = normalise_span(predicted_span)
    clean_req  = normalise_span(req_text)
    if clean_pred == clean_req:
        return True
    if len(clean_pred) >= len(clean_req) * 0.9:
        return True
    return False


def is_match(predicted_span: str, true_span: str) -> bool:
    """基本文本匹配（双向子串包含）。"""
    if not predicted_span or not true_span:
        return False
    pred = normalise_span(predicted_span)
    true = normalise_span(true_span)
    return (true in pred) or (pred in true)


def pattern_based_match(predicted_span: str, true_span: str) -> bool:
    """
    模式匹配轨道：规范化后比较（统一 be 动词形式）。
    用于捕捉被动结构不同时态/人称的等价情况。
    """
    pred_norm = normalise_syntax_span(predicted_span)
    true_norm = normalise_syntax_span(true_span)
    if not pred_norm or not true_norm:
        return False
    return (true_norm in pred_norm) or (pred_norm in true_norm)


def compute_metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"Precision": precision, "Recall": recall, "F1": f1}


# ════════════════════════════════════════════════════════════════
# 输入构造 & 输出解析（与 v1 相同，但加强提示）
# ════════════════════════════════════════════════════════════════
def build_input_message(requirement_text: str,
                        ambiguity_type: str = "Grammar Ambiguity") -> str:
    return (
        f"自然语言需求文本：{requirement_text}\n"
        f"歧义类型：{ambiguity_type}\n\n"
        "请按照分析步骤对上述需求进行语法歧义定位，并严格按照输出格式返回结果。\n"
        "特别注意：\n"
        "1. Minimal Trigger Span 必须是原文中最小的引发语法模式歧义的片段"
        "（修饰短语/名词串/被动结构/省略结构等），\n"
        "   对于 Passive-Agency 类型，只输出被动动词短语（如 be documented），不要包含主语或宾语。\n"
        "2. Pattern Readings 必须给出两种在语法模式上可成立的不同解读，"
        "并附 Grouping/Mapping 表示分组或修饰指向。"
    )


def parse_agent_output(raw: str) -> dict:
    fields = {
        "Ambiguity Type":             "",
        "Minimal Trigger Span":       "",
        "Syntax Ambiguity Category": "",
        "Pattern Readings":           "",
        "Impact on Requirement":      "",
        "Reason Analysis":            "",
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

    return fields


def extract_patterns(pattern_text: str) -> tuple:
    pattern_a = grouping_a = pattern_b = grouping_b = ""
    m_pa = re.search(
        r"Pattern A[:：]\s*(.+?)(?=Grouping/Mapping A|Pattern B|$)",
        pattern_text, re.DOTALL
    )
    m_ga = re.search(
        r"Grouping/Mapping A[:：]\s*(.+?)(?=Pattern B|$)",
        pattern_text, re.DOTALL
    )
    m_pb = re.search(
        r"Pattern B[:：]\s*(.+?)(?=Grouping/Mapping B|$)",
        pattern_text, re.DOTALL
    )
    m_gb = re.search(
        r"Grouping/Mapping B[:：]\s*(.+?)(?=$)",
        pattern_text, re.DOTALL
    )
    if m_pa: pattern_a  = m_pa.group(1).strip().lstrip("-").strip()
    if m_ga: grouping_a = m_ga.group(1).strip().lstrip("-").strip()
    if m_pb: pattern_b  = m_pb.group(1).strip().lstrip("-").strip()
    if m_gb: grouping_b = m_gb.group(1).strip().lstrip("-").strip()
    return pattern_a, grouping_a, pattern_b, grouping_b


def extract_impacts(impact_text: str) -> tuple:
    impact_a = impact_b = ""
    m_a = re.search(r"Impact A[:：]\s*(.+?)(?=Impact B|$)", impact_text, re.DOTALL)
    m_b = re.search(r"Impact B[:：]\s*(.+?)(?=$)", impact_text, re.DOTALL)
    if m_a: impact_a = m_a.group(1).strip().lstrip("-").strip()
    if m_b: impact_b = m_b.group(1).strip().lstrip("-").strip()
    return impact_a, impact_b


# ════════════════════════════════════════════════════════════════
# 高亮函数（与 v1 相同）
# ════════════════════════════════════════════════════════════════
def highlight_console(req_text: str, trigger_span: str) -> str:
    if not trigger_span or trigger_span not in req_text:
        return req_text
    return req_text.replace(trigger_span, f"{ANSI_YELLOW}{trigger_span}{ANSI_RESET}")


def highlight_csv(req_text: str, trigger_span: str) -> str:
    if not trigger_span or trigger_span not in req_text:
        return req_text
    return req_text.replace(trigger_span, f"【{trigger_span}】")


# ════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════
def main() -> None:
    localizer = CustomOpenAIDialogAgent(
        name="SyntaxAmbiguityLocalizer",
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
    logger.info(f"最终对齐后共 {total} 条，开始逐条定位语法歧义……")

    results = []
    tp = fp = fn = tn = 0
    fp_whole_sentence = 0
    fp_wrong_span     = 0
    fp_no_gt          = 0
    # ★ 新增：统计匹配轨道
    match_by_text    = 0   # 仅文本匹配命中
    match_by_pattern = 0   # 模式匹配命中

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
                "序号":                        idx,
                "需求原文":                     "",
                "高亮需求文本（【触发片段】）":   "",
                "Ambiguity Type":              "",
                "Minimal Trigger Span":        "",
                "Ground Truth（真实触发片段）":  true_span,
                "匹配结果":  ("✗ 漏检(空行)" if true_span else "— 空行") if has_gt else "— 空行",
                "命中轨道":                     "—",
                "过度标注":                     "—",
                "Syntax Ambiguity Category":  "",
                "Pattern A":                   "",
                "Grouping/Mapping A":          "",
                "Pattern B":                   "",
                "Grouping/Mapping B":          "",
                "Impact A":                    "",
                "Impact B":                    "",
                "Reason Analysis":             "",
                "Raw Output":                  "",
                "_console_highlight":          "",
            })
            continue

        logger.info(f"\n{'='*60}\n[{idx}/{total}] 正在分析：{req_text}")

        user_msg = Msg(
            name="User",
            content=build_input_message(req_text),
            role="user",
        )

        try:
            response: Msg = localizer(user_msg)
            raw_output = response.content
            logger.info(f"Agent 原始输出：\n{raw_output}")
        except Exception as e:
            logger.error(f"Agent 调用失败：{e}")
            raw_output = ""

        parsed       = parse_agent_output(raw_output)
        trigger_span = parsed["Minimal Trigger Span"]

        pattern_a, grouping_a, pattern_b, grouping_b = extract_patterns(
            parsed["Pattern Readings"]
        )
        impact_a, impact_b = extract_impacts(parsed["Impact on Requirement"])

        # ════════════════════════════════════════════════════════
        # ★ 三步互斥评估 + 双轨匹配（文本轨道 + 模式轨道）
        # ════════════════════════════════════════════════════════
        matched     = False
        over_tagged = False
        match_label = "—"
        hit_track   = "—"   # "text" / "pattern" / ""

        if has_gt:
            pred_has = bool(trigger_span.strip())
            gt_has   = bool(true_span)

            if pred_has:
                # Step 1：整句过标（最优先，FP only，不计 FN）
                if is_whole_sentence(trigger_span, req_text):
                    fp += 1
                    fp_whole_sentence += 1
                    over_tagged = True
                    match_label = "✗ 过度标注(整句)"
                    logger.warning(f"[{idx}] 过度标注：预测片段等于整句 → FP+1")

                # Step 2：正常匹配（非整句 & 真实有标注）—— 双轨匹配
                elif gt_has:
                    # 尝试文本匹配
                    if is_match(trigger_span, true_span):
                        tp += 1
                        matched = True
                        match_label = "✓ 正确"
                        hit_track = "text"
                        match_by_text += 1
                    else:
                        # 文本匹配失败，尝试模式匹配（语法规范化）
                        if pattern_based_match(trigger_span, true_span):
                            tp += 1
                            matched = True
                            match_label = "✓ 正确(模式匹配)"
                            hit_track = "pattern"
                            match_by_pattern += 1
                        else:
                            fp += 1
                            fn += 1
                            fp_wrong_span += 1
                            match_label = "✗ 错误(片段不匹配)"

                # Step 3：预测有但真实为空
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
            "序号":                        idx,
            "需求原文":                     req_text,
            "高亮需求文本（【触发片段】）":   highlighted_csv_text,
            "Ambiguity Type":              parsed["Ambiguity Type"],
            "Minimal Trigger Span":        trigger_span,
            "Ground Truth（真实触发片段）":  true_span,
            "匹配结果":                     match_label if has_gt else "—",
            "命中轨道":                     hit_track,
            "过度标注":                     "是" if over_tagged else "否",
            "Syntax Ambiguity Category":  parsed["Syntax Ambiguity Category"],
            "Pattern A":                   pattern_a,
            "Grouping/Mapping A":          grouping_a,
            "Pattern B":                   pattern_b,
            "Grouping/Mapping B":          grouping_b,
            "Impact A":                    impact_a,
            "Impact B":                    impact_b,
            "Reason Analysis":             parsed["Reason Analysis"],
            "Raw Output":                  raw_output,
            "_console_highlight":          highlighted_console_text,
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

        print("\n========== 评估指标（Evaluation Metrics v2） ==========")
        print(f"  总行数（对齐后）          : {total}")
        print(f"  非空需求条数              : {sum(1 for r in requirements if r.strip())}")
        print(f"  TP（正确定位）            : {tp}")
        print(f"    ├─ 文本匹配命中         : {match_by_text}")
        print(f"    └─ 模式匹配命中         : {match_by_pattern}")
        print(f"  FP 合计                  : {fp}")
        print(f"    ├─ 整句过度标注（多标）  : {fp_whole_sentence}")
        print(f"    ├─ 片段不匹配（错标）   : {fp_wrong_span}")
        print(f"    └─ 真实为空（误报）     : {fp_no_gt}")
        print(f"  FN（漏检/少标）           : {fn}")
        print(f"  TN（双方为空/无歧义）     : {tn}")
        print(f"  Precision                : {precision:.4f}  ({precision*100:.2f}%)")
        print(f"  Recall                   : {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  F1 Score                 : {f1:.4f}  ({f1*100:.2f}%)")
        print("======================================================\n")

        eval_df = pd.DataFrame([{
            "总行数（对齐后）":           total,
            "非空需求条数":               sum(1 for r in requirements if r.strip()),
            "TP（正确定位）":             tp,
            "TP-文本匹配":               match_by_text,
            "TP-模式匹配":               match_by_pattern,
            "FP合计":                    fp,
            "FP-整句过度标注(多标)":      fp_whole_sentence,
            "FP-片段不匹配(错标)":        fp_wrong_span,
            "FP-真实为空(误报)":          fp_no_gt,
            "FN（漏检/少标）":            fn,
            "TN（双方为空/无歧义）":      tn,
            "Precision":                 round(precision, 4),
            "Recall":                    round(recall, 4),
            "F1 Score":                  round(f1, 4),
        }])
        eval_df.to_csv(EVAL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
        logger.success(f"评估指标已保存至：{EVAL_OUTPUT_PATH}")
    else:
        print("\n未提供 ground_truth.csv，跳过评估指标计算。")

    # ── 控制台摘要 ────────────────────────────────────────────
    print("\n========== 语法歧义定位结果摘要（v2） ==========")
    for r in results:
        if not r["需求原文"]:
            continue
        match_tag = f"  [{r['匹配结果']}]" if has_gt else ""
        track_tag = (f"  (Track {r['命中轨道']})"
                     if r.get("命中轨道") not in ("—", "") else "")
        print(f"\n【{r['序号']}】{r['_console_highlight']}{match_tag}{track_tag}")
        if has_gt:
            print(f"  {ANSI_CYAN}■ Ground Truth（真实触发片段）{ANSI_RESET}: "
                  f"{r['Ground Truth（真实触发片段）']}")
        print(f"  {ANSI_YELLOW}■ Minimal Trigger Span     {ANSI_RESET}: {r['Minimal Trigger Span']}")
        if r.get("过度标注") == "是":
            print(f"  {ANSI_RED}  ⚠ 警告：预测片段为整句，视为过度标注（FP）{ANSI_RESET}")
        print(f"  {ANSI_CYAN}■ Syntax Ambiguity Category{ANSI_RESET}: {r['Syntax Ambiguity Category']}")
        print(f"  {ANSI_GREEN}■ Pattern A  {ANSI_RESET}: {r['Pattern A']}")
        print(f"  {ANSI_PURPLE}  Grouping A {ANSI_RESET}: {r['Grouping/Mapping A']}")
        print(f"  {ANSI_RED}■ Pattern B  {ANSI_RESET}: {r['Pattern B']}")
        print(f"  {ANSI_PURPLE}  Grouping B {ANSI_RESET}: {r['Grouping/Mapping B']}")
        print(f"  ■ Reason Analysis: {r['Reason Analysis']}")


if __name__ == "__main__":
    main()