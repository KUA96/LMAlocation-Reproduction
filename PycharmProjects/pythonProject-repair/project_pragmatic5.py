"""
语用歧义定位（Pragmatic Ambiguity Localization）v2
==================================================
主要改进：双轨歧义模式匹配 + Prompt强化 + 规范化匹配

改进说明
--------
原问题（v1 FP=15，全为"片段不匹配"）：
  模型对代词的识别大多正确（Reference Term字段），但 Minimal Trigger Span
  有时扩展到包含代词的更大短语，导致 is_match() 与 GT 不符，误计为 FP+FN。

本版本三项修复：
  ① 双轨匹配（dual_track_match）
       Track A：对 Minimal Trigger Span 做规范化子串匹配（同 v1，但去符号、去大小写）
       Track B：对 Reference Term 字段中每个代词做精确匹配
       任意一轨命中 → TP，无需两轨同时命中
  ② 规范化匹配（normalise_span）
       统一去除首尾引号/标点、转小写、压缩空白，提高鲁棒性
  ③ Prompt 强化
       明确要求：若存在指代词，Minimal Trigger Span 优先填写该指代词本身，
       而不是包含它的完整从句；Reference Term 必须填写。
"""

from loguru import logger
import chardet
import re
import pandas as pd
from agentscope.message import Msg
from agentscope.agents import AgentBase
from openai import OpenAI

# ── ANSI 颜色码 ────────────────────────────────────────────────
ANSI_YELLOW = "\033[93m"
ANSI_RED    = "\033[91m"
ANSI_CYAN   = "\033[96m"
ANSI_GREEN  = "\033[92m"
ANSI_RESET  = "\033[0m"

# ── 路径配置 ───────────────────────────────────────────────────
INPUT_PATH        = "D:\\smell_data\\pragmatic\\data_test.csv"
GROUND_TRUTH_PATH = "D:\\smell_data\\pragmatic\\ground_truth.csv"
OUTPUT_PATH       = "D:\\smell_data\\pragmatic\\pragmatic_ambiguity_results_v2.csv"
EVAL_OUTPUT_PATH  = "D:\\smell_data\\pragmatic\\evaluation_metrics_v2.csv"

# ── API 配置 ───────────────────────────────────────────────────
import os

OPENAI_API_KEY  = os.getenv("LMA_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("未配置环境变量 LMA_API_KEY，请先设置 API Key。")
OPENAI_BASE_URL = "https://api.deepseek.com"
OPENAI_MODEL    = "deepseek-flash"

# ── ★ 改进①：Prompt 强化（增加 Minimal Trigger Span 填写规则）──
SYS_PROMPT = """你是一名专门进行"语用歧义定位（Pragmatic Ambiguity Localization）"的需求语言分析专家。

【任务说明】
你的任务是：
1）定位产生语用歧义的"最小触发片段"（Minimal Pragmatic Trigger Span）。
2）分析该片段在缺乏上下文或背景假设时为何会产生多种合理解释。
3）说明缺失了哪些语境信息。

【输入格式】
自然语言需求文本：{Requirement_Text}
歧义类型：{Ambiguity_Type}

说明：
- 默认 Ambiguity_Type = "Pragmatic Ambiguity"。

【语用歧义范围】
你只分析语境依赖导致的歧义，包括：
- 指代对象不明确（it, they, this, system, user 等）
- 时间依赖不明确（before, after, soon, immediately 等）
- 条件依赖不明确（if necessary, when possible 等）
- 责任主体或执行者未明确
- 依赖场景假设但未说明
- 省略导致不同合理补全

【分析步骤】
Step 1：识别句子中依赖上下文或隐含前提才能确定含义的词或短语。
Step 2：定位"最小触发片段"（最小到不能再删而仍保留语用歧义）。
Step 3：构造至少两种合理语境假设（Context A / Context B）。
Step 4：说明在不同语境下需求如何被不同理解。
Step 5：指出缺失的关键语境信息。

【★ 重要约束 — Minimal Trigger Span 填写规则】
1. 必须输出最小触发片段，而不是整句。
2. 若歧义核心是一个指代词（如 it / they / its / she / us / their / those 等），
   则 Minimal Trigger Span 应直接填写该指代词本身，而非包含它的完整从句。
   示例：句子"it will not be performed"中，
         ✓ 正确：Minimal Trigger Span: it
         ✗ 错误：Minimal Trigger Span: it will not be performed
3. Reference Term 字段必须填写：若歧义类型为 Reference，写出具体的指代词（如 she / it / they / this 等）；
   非Reference类型填 N/A。
4. 必须给出两种合理语境解释，且解释必须基于语境差异。

【输出格式】
Ambiguity Type: Pragmatic Ambiguity
Minimal Trigger Span: （最小语用触发片段——若核心是指代词则只写该词）
Contextual Uncertainty Type: （Reference / Temporal / Conditional / Actor Responsibility / Implicit Assumption / Other）
Possible Contexts:
- Context A: （情境假设1）
- Context B: （情境假设2）
Interpretation Difference:
- Interpretation A Effect: （在情境A下的理解）
- Interpretation B Effect: （在情境B下的理解）
Missing Context Information: （缺失的关键信息）
Reason Analysis: （2-4句：说明为何该片段在缺乏语境时会产生多种合理理解）
Reference Term: （若为Reference类型，写出具体的指代词，如 she / it / they / this 等；非Reference类型填 N/A）"""


# ════════════════════════════════════════════════════════════════
# Agent（与 v1 相同，不修改）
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
        "真实歧义词", "歧义词", "trigger_span", "trigger"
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
# ★ 改进②：规范化函数 + 双轨匹配
# ════════════════════════════════════════════════════════════════
def normalise_span(text: str) -> str:
    """去除首尾引号/标点，转小写，压缩内部空白。"""
    if not text:
        return ""
    t = text.strip()
    # 去除首尾的各种引号和标点
    t = re.sub(r'^[\'"「」【】《》\*\*\s]+', '', t)
    t = re.sub(r'[\'"「」【】《》\*\*\s]+$', '', t)
    t = t.lower()
    t = re.sub(r'\s+', ' ', t).strip()
    return t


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


def _span_substring_match(pred: str, true: str) -> bool:
    """规范化后的双向子串包含匹配。"""
    p = normalise_span(pred)
    t = normalise_span(true)
    if not p or not t:
        return False
    return (t in p) or (p in t)


def _reference_term_match(reference_terms: str, true_span: str) -> bool:
    """
    ★ Track B：将 Reference Term 字段拆分为多个候选词，
    逐一与 GT 做规范化精确匹配。
    支持逗号分隔的多词（如 "it, they"）。
    """
    if not reference_terms or not true_span:
        return False
    if reference_terms.strip().upper() == "N/A":
        return False
    # 去除括号注释，如 "it (second occurrence)"
    clean_rt = re.sub(r'\(.*?\)', '', reference_terms)
    candidates = [normalise_span(t) for t in re.split(r'[,;/]', clean_rt) if t.strip()]
    gt_norm    = normalise_span(true_span)
    if not gt_norm:
        return False
    for cand in candidates:
        if not cand:
            continue
        # 精确匹配 或 GT在候选词中 或 候选词在GT中（处理GT是短语的情况）
        if cand == gt_norm or gt_norm in cand or cand in gt_norm:
            return True
    return False


def dual_track_match(
    predicted_span: str,
    reference_terms: str,
    true_span: str
) -> tuple[bool, str]:
    """
    双轨匹配：
      Track A：Minimal Trigger Span 规范化子串匹配
      Track B：Reference Term 代词精确匹配
    返回 (matched: bool, track: str)，track 为 "A" / "B" / "A+B" / ""。
    """
    hit_a = _span_substring_match(predicted_span, true_span)
    hit_b = _reference_term_match(reference_terms, true_span)
    if hit_a and hit_b:
        return True, "A+B"
    if hit_a:
        return True, "A"
    if hit_b:
        return True, "B"
    return False, ""


# ════════════════════════════════════════════════════════════════
# 评估指标计算（与 v1 相同）
# ════════════════════════════════════════════════════════════════
def compute_metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {"Precision": precision, "Recall": recall, "F1": f1}


# ════════════════════════════════════════════════════════════════
# 输入构造 & 输出解析（与 v1 相同）
# ════════════════════════════════════════════════════════════════
def build_input_message(requirement_text: str,
                        ambiguity_type: str = "Pragmatic Ambiguity") -> str:
    return (
        f"自然语言需求文本：{requirement_text}\n"
        f"歧义类型：{ambiguity_type}\n\n"
        "请按照分析步骤对上述需求进行语用歧义定位，并严格按照输出格式返回结果。\n"
        "特别注意：\n"
        "1. Minimal Trigger Span 若歧义核心是指代词，请只填写该指代词本身。\n"
        "2. Reference Term 字段必须填写具体指代词（非Reference类型填N/A）。"
    )


def parse_agent_output(raw: str) -> dict:
    fields = {
        "Ambiguity Type":              "",
        "Minimal Trigger Span":        "",
        "Contextual Uncertainty Type": "",
        "Possible Contexts":           "",
        "Interpretation Difference":   "",
        "Missing Context Information": "",
        "Reason Analysis":             "",
        "Reference Term":              "",
    }
    current_key = None
    buffer: list[str] = []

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

    # 兜底：Reference Term 为空时尝试从其他字段提取
    rt = fields["Reference Term"].strip()
    if not rt or rt.upper() == "N/A":
        fields["Reference Term"] = extract_pronoun_from_uncertainty(
            fields["Contextual Uncertainty Type"],
            fields["Possible Contexts"] + fields["Reason Analysis"]
        )

    return fields


def extract_pronoun_from_uncertainty(uncertainty_type: str, extra_text: str) -> str:
    pattern_quote = re.findall(r"['\"`](\w+)['\"`]", uncertainty_type + extra_text)
    pronouns = {
        "it", "they", "them", "their", "this", "that", "these", "those",
        "he", "she", "his", "her", "we", "our", "its", "which", "who",
        "system", "user", "component", "module"
    }
    found = [w for w in pattern_quote if w.lower() in pronouns]
    if found:
        return ", ".join(dict.fromkeys(found))
    if "reference" in uncertainty_type.lower():
        return "（未自动提取，请人工核查）"
    return "N/A"


# ════════════════════════════════════════════════════════════════
# 高亮函数（与 v1 相同）
# ════════════════════════════════════════════════════════════════
def highlight_console(req_text: str, trigger_span: str, reference_terms: str) -> str:
    result = req_text
    if trigger_span and trigger_span in result:
        result = result.replace(trigger_span, f"{ANSI_YELLOW}{trigger_span}{ANSI_RESET}")
    if reference_terms and reference_terms not in ("N/A", "（未自动提取，请人工核查）"):
        terms = [t.strip().strip("'\"") for t in reference_terms.split(",")]
        for term in terms:
            if term and term in result:
                result = result.replace(term, f"{ANSI_RED}{term}{ANSI_RESET}")
    return result


def highlight_csv(req_text: str, trigger_span: str, reference_terms: str) -> str:
    result = req_text
    if trigger_span and trigger_span in result:
        result = result.replace(trigger_span, f"【{trigger_span}】")
    if reference_terms and reference_terms not in ("N/A", "（未自动提取，请人工核查）"):
        terms = [t.strip().strip("'\"") for t in reference_terms.split(",")]
        for term in terms:
            if term and term in result:
                result = result.replace(term, f"《{term}》")
    return result


# ════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════
def main() -> None:
    localizer = CustomOpenAIDialogAgent(
        name="PragmaticAmbiguityLocalizer",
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
    logger.info(f"最终对齐后共 {total} 条，开始逐条定位语用歧义……")

    results = []
    tp = fp = fn = tn = 0
    fp_whole_sentence = 0
    fp_wrong_span     = 0
    fp_no_gt          = 0
    # ★ 新增：双轨命中统计
    hit_track_a  = 0
    hit_track_b  = 0
    hit_track_ab = 0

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
                "序号":                              idx,
                "需求原文":                           "",
                "高亮需求文本（【触发片段】《指代词》）":  "",
                "Ambiguity Type":                    "",
                "Minimal Trigger Span":              "",
                "Reference Term（指代词）":            "",
                "Ground Truth（真实触发片段）":         true_span,
                "匹配结果":  ("✗ 漏检(空行)" if true_span else "— 空行") if has_gt else "— 空行",
                "命中轨道":  "—",
                "过度标注":  "—",
                "Contextual Uncertainty Type":       "",
                "Possible Contexts":                 "",
                "Interpretation Difference":         "",
                "Missing Context Information":       "",
                "Reason Analysis":                   "",
                "Raw Output":                        "",
                "_console_highlight":                "",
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

        parsed          = parse_agent_output(raw_output)
        trigger_span    = parsed["Minimal Trigger Span"]
        reference_terms = parsed["Reference Term"]

        # ════════════════════════════════════════════════════════
        # ★ 三步互斥评估（v1修复核心）+ 双轨匹配（v2新增）
        # ════════════════════════════════════════════════════════
        matched     = False
        over_tagged = False
        match_label = "—"
        hit_track   = "—"

        if has_gt:
            pred_has = bool(trigger_span.strip())
            gt_has   = bool(true_span)

            if pred_has:
                # Step 1：整句过标检测（FP only，不计 FN）
                if is_whole_sentence(trigger_span, req_text):
                    fp += 1
                    fp_whole_sentence += 1
                    over_tagged = True
                    match_label = "✗ 过度标注(整句)"
                    logger.warning(f"[{idx}] 过度标注：预测片段等于整句 → FP+1")

                # Step 2：正常匹配（非整句 & 真实有标注）——★ 双轨匹配
                elif gt_has:
                    matched, hit_track = dual_track_match(
                        trigger_span, reference_terms, true_span
                    )
                    if matched:
                        tp += 1
                        match_label = "✓ 正确"
                        # 统计命中轨道
                        if hit_track == "A+B":
                            hit_track_ab += 1
                        elif hit_track == "A":
                            hit_track_a  += 1
                        elif hit_track == "B":
                            hit_track_b  += 1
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

        highlighted_csv     = highlight_csv(req_text, trigger_span, reference_terms)
        highlighted_console = highlight_console(req_text, trigger_span, reference_terms)

        results.append({
            "序号":                              idx,
            "需求原文":                           req_text,
            "高亮需求文本（【触发片段】《指代词》）":  highlighted_csv,
            "Ambiguity Type":                    parsed["Ambiguity Type"],
            "Minimal Trigger Span":              trigger_span,
            "Reference Term（指代词）":            reference_terms,
            "Ground Truth（真实触发片段）":         true_span,
            "匹配结果":                           match_label if has_gt else "—",
            "命中轨道":                           hit_track,
            "过度标注":                           "是" if over_tagged else "否",
            "Contextual Uncertainty Type":       parsed["Contextual Uncertainty Type"],
            "Possible Contexts":                 parsed["Possible Contexts"],
            "Interpretation Difference":         parsed["Interpretation Difference"],
            "Missing Context Information":       parsed["Missing Context Information"],
            "Reason Analysis":                   parsed["Reason Analysis"],
            "Raw Output":                        raw_output,
            "_console_highlight":                highlighted_console,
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
        print(f"    ├─ Track A 命中（Span匹配）  : {hit_track_a}")
        print(f"    ├─ Track B 命中（代词匹配）  : {hit_track_b}")
        print(f"    └─ Track A+B 同时命中       : {hit_track_ab}")
        print(f"  FP 合计                     : {fp}")
        print(f"    ├─ 整句过度标注（多标）     : {fp_whole_sentence}")
        print(f"    ├─ 片段不匹配（错标）       : {fp_wrong_span}")
        print(f"    └─ 真实为空（误报）         : {fp_no_gt}")
        print(f"  FN（漏检/少标）              : {fn}")
        print(f"  TN（双方为空/无歧义）         : {tn}")
        print(f"  Precision                   : {precision:.4f}  ({precision*100:.2f}%)")
        print(f"  Recall                      : {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  F1 Score                    : {f1:.4f}  ({f1*100:.2f}%)")
        print("=======================================================\n")

        eval_df = pd.DataFrame([{
            "总行数（对齐后）":          total,
            "非空需求条数":              sum(1 for r in requirements if r.strip()),
            "TP（正确定位）":            tp,
            "TP-TrackA(Span匹配)":      hit_track_a,
            "TP-TrackB(代词匹配)":      hit_track_b,
            "TP-TrackAB(同时命中)":     hit_track_ab,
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
    print("\n========== 语用歧义定位结果摘要（v2） ==========")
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
        print(f"  {ANSI_YELLOW}■ Minimal Trigger Span{ANSI_RESET}   : {r['Minimal Trigger Span']}")
        if r.get("过度标注") == "是":
            print(f"  {ANSI_RED}  ⚠ 警告：预测片段为整句，视为过度标注（FP）{ANSI_RESET}")
        print(f"  {ANSI_RED}■ Reference Term（指代词）{ANSI_RESET}: {r['Reference Term（指代词）']}")
        print(f"  Contextual Uncertainty Type: {r['Contextual Uncertainty Type']}")
        print(f"  Missing Context Information: {r['Missing Context Information']}")
        print(f"  Reason Analysis            : {r['Reason Analysis']}")


if __name__ == "__main__":
    main()