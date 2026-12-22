# 版本：Lexical Agent v6
# 基础版本：project_lexical5.py
# 修改日期：2026-12-15
# 修改原因：v5 候选解释包含中文或中英文混排，M1 Inspector 难以与英文词典义项对齐。
# 修改内容：仅增加候选解释使用英文输出的要求。
# 保持不变：定位规则、分析步骤、示例、输出格式、解析逻辑、模型参数及其他业务代码。
# 验证目标：检查英文输出对 Agent 定位性能和 Inspector 词义匹配能力的影响。
"""
词汇歧义定位（Lexical Ambiguity Localization）v2
=================================================
改进说明：增加双轨匹配机制（文本匹配 + 模式匹配）
- 对预测片段和真实片段进行规范化（去标点、转小写、压缩空白）
- 增加模式匹配轨道：处理词形变化（动词时态、名词单复数等）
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

# ── 路径配置 ──────────────────────────────────────────────────
INPUT_PATH        = "D:\\smell_data\\lexical\\data_test.csv"
GROUND_TRUTH_PATH = "D:\\smell_data\\lexical\\ground_truth.csv"
OUTPUT_PATH       = "D:\\smell_data\\lexical\\lexical_ambiguity_results_v2.csv"
EVAL_OUTPUT_PATH  = "D:\\smell_data\\lexical\\evaluation_metrics_v2.csv"

# ── API 配置 ──────────────────────────────────────────────────
import os

OPENAI_API_KEY  = os.getenv("LMA_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("未配置环境变量 LMA_API_KEY，请先设置 API Key。")
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL    = "deepseek-flash"

# ── ★ 改进：强化 Prompt，规范 Minimal Trigger Span 填写 ───────
# v6 仅在输出格式之前增加候选解释的英文输出要求。
SYS_PROMPT = """你是一名专门进行"词汇歧义定位（Lexical Ambiguity Localization）"的需求语言专家智能体。

【任务说明】
你的任务是：
1) 定位导致词汇歧义的"最小触发片段"（Minimal Ambiguity Trigger Span，通常是单个词或短语）。
2) 解释该触发片段为何具有多个可能词义/指称，从而导致需求在理解上出现分歧。
3) 给出至少两种可成立的词义解释（Sense A / Sense B），并用简短语境说明它们如何影响需求解读。

【输入格式】
自然语言需求文本：{Requirement_Text}
歧义类型：{Ambiguity_Type}

说明：
- 默认 Ambiguity_Type = "Lexical Ambiguity"。

【词汇歧义范围】
你只处理由"词或短语本身"引起的歧义，包括但不限于：
- 多义词（同形异义/一词多义）：同一词在词典层面有多个义项。
- 类别/词性歧义（POS ambiguity）：同一词可作不同词性导致不同理解（如名词/动词）。
- 指称歧义（Referent ambiguity）：同一名词短语可能指不同对象/范围（如"用户""系统""账户"未明确定义导致不同指称）。
- 缩略词/术语歧义：缩写或行业术语可能对应多个扩展或定义。

【分析步骤】
Step 1：通读需求句，找出可能存在多义的候选词/短语（优先：名词、动词、形容词、量词、术语、缩写）。
Step 2：对每个候选给出至少两种"在需求工程语境下可成立"的词义/指称解释，并判断哪一个最可能导致利益相关者分歧。
Step 3：选择"最小触发片段"：通常是最小到不能再删而仍保留歧义的词/短语。
Step 4：给出原因分析：说明该片段的多义来源（多义词/词性/术语/指称范围等）以及它会如何改变需求含义或验收标准。

【★ 重要约束 — Minimal Trigger Span 填写规则】
- 必须输出最小触发片段，不要输出整句。
- 对于多义词：输出歧义词本身（如 "bank"）。
- 对于短语：输出最小可独立引发歧义的部分（如 "kick the bucket"）。
- 不要添加引号或额外修饰（除非原文中包含）。

Sense Candidates 中的候选解释请使用英文输出。

【输出格式】
Ambiguity Type: Lexical Ambiguity
Minimal Trigger Span: （最小触发歧义的词或短语，原文摘取）
Ambiguous Token Category: （Multi-sense / POS / Term-Acronym / Referent-Range / Other）
Sense Candidates:
- Sense A: （解释1，用1句）
- Sense B: （解释2，用1句）
Impact on Requirement:
- Interpretation A Effect: （对需求含义/验收的影响，1句）
- Interpretation B Effect: （对需求含义/验收的影响，1句）
Reason Analysis: （2-4句：为什么该词/短语会多义、缺少什么定义/上下文、为什么会导致不同理解）"""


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
    logger.info(f"共读取 {len(requirements)} 行（含空行）；"
                f"非空需求 {sum(1 for r in requirements if r)} 条")
    logger.debug("前5行预览：")
    for i, r in enumerate(requirements[:5], 1):
        logger.debug(f"  [{i}] {r!r}")
    return requirements


def load_ground_truth(filepath: str) -> list[str]:
    encoding = detect_encoding(filepath)
    with open(filepath, "r", encoding=encoding, errors="replace") as f:
        lines = f.readlines()
    gt_list = [line.rstrip("\n").rstrip("\r").strip() for line in lines]
    header_keywords = {"ground_truth", "gt", "ambiguity", "label",
                       "true_span", "真实歧义词", "歧义词"}
    if gt_list and gt_list[0].strip().lower() in header_keywords:
        logger.info(f"检测到表头行：'{gt_list[0]}'，已跳过。")
        gt_list = gt_list[1:]
    logger.info(f"已加载 ground truth：共 {len(gt_list)} 条标注")
    logger.debug("前5条预览：")
    for i, g in enumerate(gt_list[:5], 1):
        logger.debug(f"  [{i}] {g!r}")
    return gt_list


def align_lists(requirements: list[str],
                ground_truths: list[str]) -> tuple[list[str], list[str]]:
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
# ★ 新增：规范化 + 双轨匹配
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


def normalise_morphology(text: str) -> str:
    """
    形态规范化：将常见词形变化映射到原型，用于模式匹配。
    处理：
        - 动词过去式/过去分词 → 原形
        - 名词复数 → 单数
        - 动词第三人称单数 → 原形
    """
    if not text:
        return ""
    norm = normalise_span(text)

    # 简单规则：尝试去除常见后缀（适用于英文）
    # 动词过去式/过去分词 -ed
    norm = re.sub(r'\b(\w+)ed\b', r'\1', norm)
    # 动词第三人称单数 -es, -s
    norm = re.sub(r'\b(\w+)es\b', r'\1', norm)
    norm = re.sub(r'\b(\w+)s\b', r'\1', norm)
    # 名词复数 -ies
    norm = re.sub(r'\b(\w+)ies\b', r'\1y', norm)
    # 动词进行时 -ing
    norm = re.sub(r'\b(\w+)ing\b', r'\1', norm)

    # 特殊处理不规则动词（可扩展）
    irregular = {
        "kicked": "kick",
        "brought": "bring",
        "taught": "teach",
        "thought": "think",
        "caught": "catch",
        "fought": "fight",
        "found": "find",
        "held": "hold",
        "kept": "keep",
        "left": "leave",
        "lost": "lose",
        "made": "make",
        "meant": "mean",
        "paid": "pay",
        "said": "say",
        "sold": "sell",
        "sent": "send",
        "shut": "shut",
        "sat": "sit",
        "spent": "spend",
        "stood": "stand",
        "took": "take",
        "told": "tell",
        "understood": "understand",
        "woke": "wake",
        "worn": "wear",
        "won": "win",
        "written": "write",
    }
    words = norm.split()
    for i, w in enumerate(words):
        if w in irregular:
            words[i] = irregular[w]
    norm = " ".join(words)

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
    """基本文本匹配（规范化后的双向子串包含）。"""
    if not predicted_span or not true_span:
        return False
    pred = normalise_span(predicted_span)
    true = normalise_span(true_span)
    return (true in pred) or (pred in true)


def pattern_based_match(predicted_span: str, true_span: str) -> bool:
    """
    模式匹配轨道：将预测和真实片段进行形态规范化后比较。
    """
    pred_norm = normalise_morphology(predicted_span)
    true_norm = normalise_morphology(true_span)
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
                        ambiguity_type: str = "Lexical Ambiguity") -> str:
    return (
        f"自然语言需求文本：{requirement_text}\n"
        f"歧义类型：{ambiguity_type}\n\n"
        "请按照分析步骤对上述需求进行词汇歧义定位，并严格按照输出格式返回结果。\n"
        "特别注意：Minimal Trigger Span 必须是原文中最小的歧义词或短语，不得输出整句。"
    )


def parse_agent_output(raw: str) -> dict:
    fields = {
        "Ambiguity Type":           "",
        "Minimal Trigger Span":     "",
        "Ambiguous Token Category": "",
        "Sense Candidates":         "",
        "Impact on Requirement":    "",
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
    return fields


def extract_senses(sense_candidates: str) -> tuple[str, str]:
    import re
    sense_a = sense_b = ""
    match_a = re.search(r"Sense A[:：]\s*(.+?)(?=\n|Sense B|$)", sense_candidates, re.DOTALL)
    match_b = re.search(r"Sense B[:：]\s*(.+?)(?=\n|$)", sense_candidates, re.DOTALL)
    if match_a:
        sense_a = match_a.group(1).strip()
    if match_b:
        sense_b = match_b.group(1).strip()
    return sense_a, sense_b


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
# 主流程（集成双轨匹配）
# ════════════════════════════════════════════════════════════════
def main() -> None:
    localizer = CustomOpenAIDialogAgent(
        name="LexicalAmbiguityLocalizer",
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
    logger.info(f"最终对齐后共 {total} 条，开始逐条定位词汇歧义……")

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
                "序号":                          idx,
                "需求原文":                       "",
                "高亮需求文本（【歧义词】）":        "",
                "Ambiguity Type":                "",
                "Minimal Trigger Span（歧义词）": "",
                "Ground Truth（真实歧义词）":      true_span,
                "匹配结果":   ("✗ 漏检(空行)" if true_span else "— 空行") if has_gt else "— 空行",
                "命中轨道":   "—",
                "过度标注":   "—",
                "Ambiguous Token Category":      "",
                "Sense A":                       "",
                "Sense B":                       "",
                "Impact on Requirement":         "",
                "Reason Analysis":               "",
                "Raw Output":                    "",
                "_console_highlight":            "",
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
        sense_a, sense_b = extract_senses(parsed["Sense Candidates"])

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
                # Step 1：整句过标检测（最优先，FP only，不计 FN）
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
                        # 文本匹配失败，尝试模式匹配（形态规范化）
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
            "序号":                          idx,
            "需求原文":                       req_text,
            "高亮需求文本（【歧义词】）":        highlighted_csv_text,
            "Ambiguity Type":                parsed["Ambiguity Type"],
            "Minimal Trigger Span（歧义词）": trigger_span,
            "Ground Truth（真实歧义词）":      true_span,
            "匹配结果":                       match_label if has_gt else "—",
            "命中轨道":                       hit_track,
            "过度标注":                       "是" if over_tagged else "否",
            "Ambiguous Token Category":      parsed["Ambiguous Token Category"],
            "Sense A":                       sense_a,
            "Sense B":                       sense_b,
            "Impact on Requirement":         parsed["Impact on Requirement"],
            "Reason Analysis":               parsed["Reason Analysis"],
            "Raw Output":                    raw_output,
            "_console_highlight":            highlighted_console_text,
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
        print(f"  总行数（对齐后）             : {total}")
        print(f"  非空需求条数                 : {sum(1 for r in requirements if r.strip())}")
        print(f"  TP（正确定位）               : {tp}")
        print(f"    ├─ 文本匹配命中            : {match_by_text}")
        print(f"    └─ 模式匹配命中            : {match_by_pattern}")
        print(f"  FP 合计                     : {fp}")
        print(f"    ├─ 整句过度标注（多标）     : {fp_whole_sentence}")
        print(f"    ├─ 片段不匹配（错标）       : {fp_wrong_span}")
        print(f"    └─ 真实为空（误报）         : {fp_no_gt}")
        print(f"  FN（漏检/少标）              : {fn}")
        print(f"  TN（双方为空/无歧义）         : {tn}")
        print(f"  Precision                   : {precision:.4f}  ({precision*100:.2f}%)")
        print(f"  Recall                      : {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  F1 Score                    : {f1:.4f}  ({f1*100:.2f}%)")
        print("====================================================\n")

        eval_df = pd.DataFrame([{
            "总行数（对齐后）":          total,
            "非空需求条数":              sum(1 for r in requirements if r.strip()),
            "TP（正确定位）":            tp,
            "TP-文本匹配":              match_by_text,
            "TP-模式匹配":              match_by_pattern,
            "FP合计":                   fp,
            "FP-整句过度标注(多标)":     fp_whole_sentence,
            "FP-片段不匹配(错标)":       fp_wrong_span,
            "FP-真实为空(误报)":         fp_no_gt,
            "FN（漏检/少标）":           fn,
            "TN（双方为空/无歧义）":     tn,
            "Precision":                round(precision, 4),
            "Recall":                   round(recall, 4),
            "F1 Score":                 round(f1, 4),
        }])
        eval_df.to_csv(EVAL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
        logger.success(f"评估指标已保存至：{EVAL_OUTPUT_PATH}")
    else:
        print("\n未提供 ground_truth.csv，跳过评估指标计算。")

    # ── 控制台摘要 ────────────────────────────────────────────
    print("\n========== 词汇歧义定位结果摘要（v2） ==========")
    for r in results:
        if not r["需求原文"]:
            continue
        match_tag = f"  [{r['匹配结果']}]" if has_gt else ""
        track_tag = (f"  (Track {r['命中轨道']})"
                     if r.get("命中轨道") not in ("—", "") else "")
        print(f"\n【{r['序号']}】{r['_console_highlight']}{match_tag}{track_tag}")
        if has_gt:
            print(f"  {ANSI_CYAN}■ Ground Truth（真实歧义词）{ANSI_RESET}   : "
                  f"{r['Ground Truth（真实歧义词）']}")
        print(f"  {ANSI_YELLOW}■ Minimal Trigger Span（歧义词）{ANSI_RESET}: "
              f"{r['Minimal Trigger Span（歧义词）']}")
        if r.get("过度标注") == "是":
            print(f"  {ANSI_RED}  ⚠ 警告：预测片段为整句，视为过度标注（FP）{ANSI_RESET}")
        print(f"  {ANSI_CYAN}■ Ambiguous Token Category{ANSI_RESET}     : "
              f"{r['Ambiguous Token Category']}")
        print(f"  {ANSI_GREEN}■ Sense A{ANSI_RESET}: {r['Sense A']}")
        print(f"  {ANSI_RED}■ Sense B{ANSI_RESET}: {r['Sense B']}")
        print(f"  ■ Reason Analysis: {r['Reason Analysis']}")


if __name__ == "__main__":
    main()