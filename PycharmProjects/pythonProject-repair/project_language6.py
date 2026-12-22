"""
语言错误歧义定位（Language Error Ambiguity Localization）v2
============================================================
改进说明：增加双轨匹配机制（文本匹配 + 模式匹配）
- 对预测片段和真实片段进行规范化（统一 be 动词、去标点、转小写）
- 增加模式匹配轨道：处理被动结构、时态变形等导致的形态差异
- 当文本匹配失败时，尝试模式匹配，若成功则仍计为 TP
- 新增“命中轨道”字段，区分文本匹配 / 模式匹配
- 强化 Prompt，进一步规范 Minimal Trigger Span 的填写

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
ANSI_RESET  = "\033[0m"

# ── 路径配置（语言错误版本）───────────────────────────────────
INPUT_PATH        = "D:\\smell_data\\language_error\\data_test.csv"
GROUND_TRUTH_PATH = "D:\\smell_data\\language_error\\ground_truth.csv"
OUTPUT_PATH       = "D:\\smell_data\\language_error\\language_error_ambiguity_results_v2.csv"
EVAL_OUTPUT_PATH  = "D:\\smell_data\\language_error\\evaluation_metrics_v2.csv"

# ── API 配置 ──────────────────────────────────────────────────
import os

OPENAI_API_KEY = os.getenv("LMA_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("未配置环境变量 LMA_API_KEY，请先设置 API Key。")
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL    = "deepseek-flash"

# ── ★ 改进：强化 Prompt，规范 Minimal Trigger Span ───────────
SYS_PROMPT = """你是一名专门进行"语言错误歧义定位（Language Error Ambiguity Localization）"的需求语言质量专家智能体。

【任务说明】
你的任务是：
1）定位导致歧义/误解的"最小错误触发片段"（Minimal Error Trigger Span）。
2）说明该错误如何引发歧义：使句子出现多种可能修正或多种可理解方式，从而导致不同的需求解释。
3）给出至少两种"合理的修正/补全方案"（Fix A / Fix B），并说明它们如何导致不同的需求含义或验收标准。

【输入格式】
自然语言需求文本：{Requirement_Text}
歧义类型：{Ambiguity_Type}

说明：
- 默认 Ambiguity_Type = "Language Error Ambiguity"。

【语言错误歧义范围】
你只处理由语言错误导致的歧义，包括但不限于：
- 拼写错误/错别字导致的词形混淆（如 form/from，trail/trial）。
- 语法一致性错误（主谓一致、单复数、代词一致：their/its 等）。
- 标点错误导致的结构不清（逗号缺失/多余，列表分隔不清）。
- 词序错误/缺词/多词导致的多种可补全方式。
- 时态/语态错误导致责任或时间关系不清。
- 冠词/介词误用导致角色或关系不清。

【分析步骤】
Step 1：识别句子中的语言错误点（拼写、语法一致、标点、缺词、词序、介词/冠词、时态/语态等）。
Step 2：定位"最小错误触发片段"：最小到不能再缩小、且仍是导致歧义的错误片段（通常是1个词、1处标点、或一个短语缺失位置）。
Step 3：说明该错误为什么会造成歧义：
  - 可能对应多个合理的更正候选；或
  - 使句子可以被多种方式补全/修复；或
  - 使读者对角色、数量、指代、关系产生不同理解。
Step 4：给出至少两种合理修正方案（Fix A / Fix B），并分别说明修正后需求含义/验收标准的差异。
Step 5：原因分析：指出歧义根源是"错误导致信息编码不稳定"，需要通过更正拼写/语法/标点/补全缺失成分来消歧。

【★ 重要约束 — Minimal Trigger Span 填写规则】
- 必须输出最小触发片段，而不是整句。
- 对于拼写错误：输出错误的词本身（如 "Winstons"）。
- 对于主谓一致错误：输出导致不一致的词（如 "were"、"paints"）。
- 对于时态/语态错误：输出错误形式的动词（如 "be hold"、"has process"）。
- 不得输出包含多个词的完整从句（除非错误本身是一个短语，如 "a little songs"）。

【输出格式（每次严格按此格式输出，不得增删字段）】
Ambiguity Type: Language Error Ambiguity
Minimal Trigger Span: （最小错误触发片段：原文中的错词/错标点/缺失位置描述）
Error Category: （Spelling / Agreement / Punctuation / Missing-Word / Word-Order / Tense-Voice / Preposition-Article / Other）
Observed Issue: （1句：描述发现的具体错误现象）
Fix Candidates:
- Fix A: （修正方案A：给出修正后的片段或句子关键部分）
- Fix B: （修正方案B：给出修正后的片段或句子关键部分）
Impact on Requirement:
- Impact A: （采用Fix A后需求含义/验收的变化，1句）
- Impact B: （采用Fix B后需求含义/验收的变化，1句）
Reason Analysis: （2-4句：说明该错误为何会导致多种合理修正/理解，以及缺失/错误信息如何影响需求一致性与可验收性）"""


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
# 工具函数（基本保持不变，增加规范化函数）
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
        "真实歧义词", "歧义词", "trigger_span", "trigger", "真实错误片段"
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
# ★ 新增：规范化 + 双轨匹配
# ════════════════════════════════════════════════════════════════
def normalise_span(text: str) -> str:
    """去除首尾引号/标点，转小写，压缩空白。"""
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r'^[\'"「」【】《》\*\*\s]+', '', t)
    t = re.sub(r'[\'"「」【】《》\*\*\s]+$', '', t)
    t = t.lower()
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def normalise_verb_span(text: str) -> str:
    """
    语法规范化：先进行基本规范化，再将 be 动词统一为 "be"。
    用于匹配被动结构的不同时态/人称。
    """
    norm = normalise_span(text)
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
    模式匹配轨道：
    1. 规范化后比较（统一 be 动词）
    2. 特殊规则：若 GT 是动词原形，预测片段是 "be + 动词原形" 或 "has + 动词原形" 等，视为匹配
    """
    pred_norm = normalise_verb_span(predicted_span)
    true_norm = normalise_verb_span(true_span)
    if pred_norm and true_norm and (true_norm in pred_norm or pred_norm in true_norm):
        return True

    # 特殊规则：处理时态/语态错误（如 "be hold" 与 "hold"）
    # 如果 true_span 是动词原形，且 predicted_span 包含 "be "+true_span 或 "has "+true_span 等
    true_orig = normalise_span(true_span)
    pred_orig = normalise_span(predicted_span)
    if true_orig and pred_orig:
        # 检查 "be + 原形" 或 "has + 原形" 模式
        if re.search(rf'\bbe\s+{re.escape(true_orig)}\b', pred_orig):
            return True
        if re.search(rf'\b(has|had)\s+{re.escape(true_orig)}\b', pred_orig):
            return True
        # 检查 "原形" 是否在 "原形-ed" 中（如 "process" 在 "processed" 中）
        # 注意：这可能会引入误判，但语言错误中常见
        if true_orig in pred_orig and len(pred_orig) - len(true_orig) <= 2:
            # 如果预测片段只比 GT 多了一两个字符（如 -ed, -ing）
            return True
    return False


def compute_metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"Precision": precision, "Recall": recall, "F1": f1}


# ════════════════════════════════════════════════════════════════
# Agent 相关（基本不变，但增加输入提示强化）
# ════════════════════════════════════════════════════════════════
def build_input_message(requirement_text: str,
                        ambiguity_type: str = "Language Error Ambiguity") -> str:
    return (
        f"自然语言需求文本：{requirement_text}\n"
        f"歧义类型：{ambiguity_type}\n\n"
        "请按照分析步骤对上述需求进行语言错误歧义定位，并严格按照输出格式返回结果。\n"
        "特别注意：Minimal Trigger Span 必须是原文中最小的错误词或短语，不得输出整句。"
    )


def parse_agent_output(raw: str) -> dict:
    fields = {
        "Ambiguity Type":    "",
        "Minimal Trigger Span": "",
        "Error Category":    "",
        "Observed Issue":    "",
        "Fix Candidates":    "",
        "Impact on Requirement": "",
        "Reason Analysis":   "",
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


def extract_fixes(fix_candidates: str) -> tuple[str, str]:
    import re
    fix_a = fix_b = ""
    m_a = re.search(r"Fix A[:：]\s*(.+?)(?=Fix B|$)", fix_candidates, re.DOTALL)
    m_b = re.search(r"Fix B[:：]\s*(.+?)(?=$)", fix_candidates, re.DOTALL)
    if m_a: fix_a = m_a.group(1).strip().lstrip("-").strip()
    if m_b: fix_b = m_b.group(1).strip().lstrip("-").strip()
    return fix_a, fix_b


def highlight_console(req_text: str, trigger_span: str) -> str:
    if not trigger_span or trigger_span not in req_text:
        return req_text
    return req_text.replace(trigger_span, f"{ANSI_YELLOW}{trigger_span}{ANSI_RESET}")


def highlight_csv(req_text: str, trigger_span: str) -> str:
    if not trigger_span or trigger_span not in req_text:
        return req_text
    return req_text.replace(trigger_span, f"【{trigger_span}】")


# ════════════════════════════════════════════════════════════════
# 主流程（集成双轨匹配）
# ════════════════════════════════════════════════════════════════
def main() -> None:
    localizer = CustomOpenAIDialogAgent(
        name="LanguageErrorAmbiguityLocalizer",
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
    logger.info(f"最终对齐后共 {total} 条，开始逐条定位语言错误歧义……")

    results = []
    tp = fp = fn = tn = 0
    fp_whole_sentence = 0
    fp_wrong_span     = 0
    fp_no_gt          = 0
    # ★ 新增：双轨命中统计
    match_by_text    = 0
    match_by_pattern = 0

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
                "序号": idx, "需求原文": "", "高亮需求文本（【错误词】）": "",
                "Ambiguity Type": "", "Minimal Trigger Span": "",
                "Ground Truth（真实错误片段）": true_span,
                "匹配结果": ("✗ 漏检(空行)" if true_span else "— 空行") if has_gt else "— 空行",
                "命中轨道": "—",
                "过度标注": "—",
                "Error Category": "", "Observed Issue": "",
                "Fix A": "", "Fix B": "",
                "Impact on Requirement": "", "Reason Analysis": "",
                "Raw Output": "", "_console_highlight": "",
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
        fix_a, fix_b = extract_fixes(parsed["Fix Candidates"])

        # ════════════════════════════════════════════════════════
        # ★ 三步互斥评估 + 双轨匹配
        # ════════════════════════════════════════════════════════
        matched     = False
        over_tagged = False
        match_label = "—"
        hit_track   = "—"

        if has_gt:
            pred_has = bool(trigger_span.strip())
            gt_has   = bool(true_span)

            if pred_has:
                # Step 1：整句过标检测（最优先，互斥后续步骤）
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
                        # 文本匹配失败，尝试模式匹配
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
                # 预测为空
                if gt_has:
                    fn += 1
                    match_label = "✗ 漏检(少标)"
                else:
                    tn += 1
                    match_label = "— 无错误"

        highlighted_csv_text     = highlight_csv(req_text, trigger_span)
        highlighted_console_text = highlight_console(req_text, trigger_span)

        results.append({
            "序号":                      idx,
            "需求原文":                   req_text,
            "高亮需求文本（【错误词】）":   highlighted_csv_text,
            "Ambiguity Type":            parsed["Ambiguity Type"],
            "Minimal Trigger Span":      trigger_span,
            "Ground Truth（真实错误片段）": true_span,
            "匹配结果":                   match_label if has_gt else "—",
            "命中轨道":                   hit_track,
            "过度标注":                   "是" if over_tagged else "否",
            "Error Category":            parsed["Error Category"],
            "Observed Issue":            parsed["Observed Issue"],
            "Fix A":                     fix_a,
            "Fix B":                     fix_b,
            "Impact on Requirement":     parsed["Impact on Requirement"],
            "Reason Analysis":           parsed["Reason Analysis"],
            "Raw Output":                raw_output,
            "_console_highlight":        highlighted_console_text,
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
        print(f"  总行数（对齐后）           : {total}")
        print(f"  非空需求条数               : {sum(1 for r in requirements if r.strip())}")
        print(f"  TP（正确定位）             : {tp}")
        print(f"    ├─ 文本匹配命中          : {match_by_text}")
        print(f"    └─ 模式匹配命中          : {match_by_pattern}")
        print(f"  FP 合计                   : {fp}")
        print(f"    ├─ 整句过度标注（多标）   : {fp_whole_sentence}")
        print(f"    ├─ 片段不匹配（错标）    : {fp_wrong_span}")
        print(f"    └─ 真实为空（误报）      : {fp_no_gt}")
        print(f"  FN（漏检/少标）            : {fn}")
        print(f"  TN（双方为空/无错误）      : {tn}")
        print(f"  Precision                 : {precision:.4f}  ({precision*100:.2f}%)")
        print(f"  Recall                    : {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  F1 Score                  : {f1:.4f}  ({f1*100:.2f}%)")
        print("====================================================\n")

        eval_df = pd.DataFrame([{
            "总行数（对齐后）":       total,
            "非空需求条数":           sum(1 for r in requirements if r.strip()),
            "TP（正确定位）":         tp,
            "TP-文本匹配":           match_by_text,
            "TP-模式匹配":           match_by_pattern,
            "FP合计":                fp,
            "FP-整句过度标注(多标)":  fp_whole_sentence,
            "FP-片段不匹配(错标)":    fp_wrong_span,
            "FP-真实为空(误报)":      fp_no_gt,
            "FN（漏检/少标）":        fn,
            "TN（双方为空/无错误）":  tn,
            "Precision":             round(precision, 4),
            "Recall":                round(recall, 4),
            "F1 Score":              round(f1, 4),
        }])
        eval_df.to_csv(EVAL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
        logger.success(f"评估指标已保存至：{EVAL_OUTPUT_PATH}")
    else:
        print("\n未提供 ground_truth.csv，跳过评估指标计算。")

    # ── 控制台摘要 ────────────────────────────────────────────
    print("\n========== 语言错误歧义定位结果摘要（v2） ==========")
    for r in results:
        if not r["需求原文"]:
            continue
        match_tag = f"  [{r['匹配结果']}]" if has_gt else ""
        track_tag = (f"  (Track {r['命中轨道']})"
                     if r.get("命中轨道") not in ("—", "") else "")
        print(f"\n【{r['序号']}】{r['_console_highlight']}{match_tag}{track_tag}")
        if has_gt:
            print(f"  {ANSI_CYAN}■ Ground Truth（真实错误片段）{ANSI_RESET}: "
                  f"{r['Ground Truth（真实错误片段）']}")
        print(f"  {ANSI_YELLOW}■ Minimal Trigger Span{ANSI_RESET}: {r['Minimal Trigger Span']}")
        if r["过度标注"] == "是":
            print(f"  {ANSI_RED}  ⚠ 警告：预测片段为整句，视为过度标注（FP）{ANSI_RESET}")
        print(f"  {ANSI_CYAN}■ Error Category{ANSI_RESET}  : {r['Error Category']}")
        print(f"  {ANSI_GREEN}■ Fix A{ANSI_RESET}: {r['Fix A']}")
        print(f"  {ANSI_RED}■ Fix B{ANSI_RESET}: {r['Fix B']}")
        print(f"  ■ Reason Analysis: {r['Reason Analysis']}")


if __name__ == "__main__":
    main()