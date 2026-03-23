"""Teacher prompt templates for VA prediction.

v1: Original English zero-shot prompt with 3-bin hints.
v2: Improved prompt with:
    - Detailed arousal scale anchors
    - Language-aware (Chinese for ZHO)
    - 5-bin arousal hints for finer granularity
    - Few-shot examples for calibration
"""

from src.methods.D7_expl_teacher.va_bins import va_pair_to_coarse_labels

# ============================================================
# v1 — Original (kept for backward compatibility)
# ============================================================

V1_SYSTEM = """\
You are an expert annotator for dimensional sentiment analysis. \
Given a text and an aspect term, you predict the Valence (pleasantness, 1-9) \
and Arousal (activation/intensity, 1-9) that the text expresses toward the aspect. \
You also provide a brief explanation and a self-assessed quality score.

Output STRICTLY as a single JSON object with these keys:
- "teacher_v": float in [1.00, 9.00]
- "teacher_a": float in [1.00, 9.00]
- "teacher_confidence": float in [0.0, 1.0]
- "teacher_explanation": string (1-3 sentences, concise)
- "teacher_expl_quality": float in [0.0, 1.0]

Do NOT output anything outside the JSON object. No markdown, no commentary."""

V1_USER = """\
Text: {text}
Aspect: {aspect}
Hint — coarse valence bin: {valence_bin}, coarse arousal bin: {arousal_bin}

Predict the Valence and Arousal scores for the aspect in the text. \
Output a single JSON object."""

# ============================================================
# v2 — Improved: Chinese, detailed arousal, few-shot, 5-bin
# ============================================================

V2_SYSTEM_ZHO = """\
你是一位维度情感分析专家标注员。给定一段文本和一个立场对象（aspect），你需要预测文本对该 aspect 表达的 Valence（效价）和 Arousal（唤醒度）连续分数。

## 量表定义

**Valence（效价）**：文本对 aspect 表达的情感愉悦程度。
- 1 = 极度负面/不愉快（强烈的愤怒、厌恶、悲伤）
- 3 = 较为负面（批评、不满、担忧）
- 5 = 中性（客观陈述、无明显情感倾向）
- 7 = 较为正面（赞同、支持、乐观）
- 9 = 极度正面/愉快（强烈的赞美、热情支持）

**Arousal（唤醒度）**：文本对 aspect 表达的情绪激活/激动程度。注意：arousal 与 valence 独立，正面和负面情感都可以有高或低的 arousal。
- 1-3 = 低唤醒（平静、冷淡、客观陈述、无情绪波动）
- 4-4.5 = 偏低唤醒（温和、平淡、轻微关注）
- 4.5-5.5 = 中等唤醒（一般性讨论、适度关心、常规表达）
- 5.5-6.0 = 偏高唤醒（明显的情绪投入、较强的关注或担忧）
- 6.0-7.0 = 高唤醒（激动、愤怒、强烈呼吁、感叹）
- 7-9 = 极高唤醒（极度激动、爆发性情绪、脏话/感叹词）

## 输出格式

严格输出一个 JSON 对象，包含以下字段：
- "teacher_v": float，范围 [1.00, 9.00]
- "teacher_a": float，范围 [1.00, 9.00]
- "teacher_confidence": float，范围 [0.0, 1.0]
- "teacher_explanation": string（1-3句简要解释，用中文）
- "teacher_expl_quality": float，范围 [0.0, 1.0]

不要输出 JSON 对象以外的任何内容。"""

V2_FEWSHOT_ZHO = """\
## 参考示例

示例1:
文本: "民間自發的保育行動值得支持"
Aspect: 保育行動
→ V=6.75, A=5.88
解释: 文本对保育行动表达了明确的正面支持态度（V偏高），语气肯定但较为平和，没有强烈的情绪波动（A中等偏高）。

示例2:
文本: "對於環保跟氣候變遷，我的看法都是人類的影響微不足道"
Aspect: 人類的影響
→ V=4.38, A=4.12
解释: 文本对人类影响持轻视/否定态度（V偏低），但语气平淡冷漠，缺乏情绪投入（A偏低）。

示例3:
文本: "可能使得中國和印度等主要污染國更加有恃無恐，不再堅守它們曾應允的承諾。"
Aspect: 主要污染國
→ V=3.50, A=5.67
解释: 文本对主要污染国表达了明显的负面批评（V低），措辞较为强烈（"有恃無恐"），情绪投入较高（A偏高）。

示例4:
文本: "全球目前每年因冰蓋融化流失的冰量高達 3,700 億噸，自 1990 年代以來損失速度已增加四倍。"
Aspect: 損失速度
→ V=3.67, A=6.00
解释: 文本通过惊人的数据强调损失速度之快（V负面），数字的冲击力和"增加四倍"的表述带来较高的情绪唤醒（A高）。"""

V2_USER_ZHO = """\
文本: {text}
Aspect: {aspect}
参考区间 — 效价: {valence_bin}，唤醒度: {arousal_bin}

请预测文本对该 aspect 的 Valence 和 Arousal 分数。输出一个 JSON 对象。"""

# ============================================================
# v2 — English version (for ENG track)
# ============================================================

V2_SYSTEM_ENG = """\
You are an expert annotator for dimensional sentiment analysis. Given a text and an aspect term, predict the Valence and Arousal scores that the text expresses toward the aspect.

## Scale Definitions

**Valence**: How pleasant/unpleasant the sentiment toward the aspect is.
- 1 = Extremely negative (strong anger, disgust, sadness)
- 3 = Moderately negative (criticism, dissatisfaction, worry)
- 5 = Neutral (objective statement, no clear sentiment)
- 7 = Moderately positive (approval, support, optimism)
- 9 = Extremely positive (strong praise, enthusiastic support)

**Arousal**: How emotionally activated/intense the expression is. Arousal is independent of valence — both positive and negative sentiments can be high or low arousal.
- 1-3 = Low arousal (calm, detached, matter-of-fact, no emotional engagement)
- 3-4.5 = Mild arousal (gentle, understated, slight concern or interest)
- 4.5-5.5 = Moderate arousal (typical discussion, moderate engagement)
- 5.5-6.5 = Elevated arousal (clear emotional investment, notable concern or enthusiasm)
- 6.5-8 = High arousal (agitated, angry, passionate, exclamatory)
- 8-9 = Extreme arousal (explosive emotion, profanity, intense outbursts)

## Output Format

Output STRICTLY as a single JSON object with these keys:
- "teacher_v": float in [1.00, 9.00]
- "teacher_a": float in [1.00, 9.00]
- "teacher_confidence": float in [0.0, 1.0]
- "teacher_explanation": string (1-3 sentences, concise)
- "teacher_expl_quality": float in [0.0, 1.0]

Do NOT output anything outside the JSON object. No markdown, no commentary."""

V2_USER_ENG = """\
Text: {text}
Aspect: {aspect}
Reference range — valence: {valence_bin}, arousal: {arousal_bin}

Predict the Valence and Arousal scores for the aspect in the text. \
Output a single JSON object."""


LANG_DISPLAY_NAME = {
    "eng": "English",
    "deu": "German",
    "swa": "Swahili",
    "jpn": "Japanese",
    "rus": "Russian",
    "ukr": "Ukrainian",
    "zho": "Chinese",
}


def _with_language_rule(system_prompt: str, lang: str) -> str:
    """Attach strict explanation-language rule for non-zho prompts."""
    target = LANG_DISPLAY_NAME.get(lang, "the same language as the input text")
    rule = (
        "\n\n## Language Rule\n"
        "The field \"teacher_explanation\" MUST be written in the same language as the input text.\n"
        f"For this dataset, prefer {target}. Do not switch to another language."
    )
    return system_prompt + rule


# ============================================================
# 5-bin arousal labels (finer granularity for v2)
# ============================================================

AROUSAL_5BIN_EDGES = [1.0, 3.5, 4.5, 5.5, 6.5, 9.0]
AROUSAL_5BIN_NAMES_ZHO = ["低唤醒(1-3.5)", "偏低(3.5-4.5)", "中等(4.5-5.5)",
                          "偏高(5.5-6.5)", "高唤醒(6.5-9)"]
AROUSAL_5BIN_NAMES_ENG = ["low(1-3.5)", "mild(3.5-4.5)", "moderate(4.5-5.5)",
                          "elevated(5.5-6.5)", "high(6.5-9)"]

VALENCE_5BIN_EDGES = [1.0, 2.6, 4.2, 5.8, 7.4, 9.0]
VALENCE_5BIN_NAMES_ZHO = ["极负面(1-2.6)", "负面(2.6-4.2)", "中性(4.2-5.8)",
                          "正面(5.8-7.4)", "极正面(7.4-9)"]
VALENCE_5BIN_NAMES_ENG = ["very_neg(1-2.6)", "neg(2.6-4.2)", "neutral(4.2-5.8)",
                          "pos(5.8-7.4)", "very_pos(7.4-9)"]


def _bin_index(value: float, edges: list[float]) -> int:
    """Map value to bin index given edges."""
    value = max(edges[0], min(edges[-1], value))
    for i in range(len(edges) - 1):
        if value < edges[i + 1] or i == len(edges) - 2:
            return i
    return len(edges) - 2


def va_to_bin_labels_v2(v: float, a: float, lang: str = "zho") -> dict:
    """Map VA pair to v2 5-bin string labels."""
    if lang == "zho":
        v_names, a_names = VALENCE_5BIN_NAMES_ZHO, AROUSAL_5BIN_NAMES_ZHO
    else:
        v_names, a_names = VALENCE_5BIN_NAMES_ENG, AROUSAL_5BIN_NAMES_ENG

    v_id = _bin_index(v, VALENCE_5BIN_EDGES)
    a_id = _bin_index(a, AROUSAL_5BIN_EDGES)
    return {"valence_bin": v_names[v_id], "arousal_bin": a_names[a_id]}


# ============================================================
# Prompt selection API
# ============================================================

def get_prompts(version: str = "v1", lang: str = "eng"):
    """Return (system_prompt, user_template, fewshot_str, bin_func).

    bin_func: callable(v, a) -> {"valence_bin": str, "arousal_bin": str}
    """
    if version == "v1":
        def bin_func(v, a):
            labels = va_pair_to_coarse_labels(v, a)
            return {"valence_bin": labels["valence_bin"],
                    "arousal_bin": labels["arousal_bin"]}
        return V1_SYSTEM, V1_USER, "", bin_func

    # v2
    if lang == "zho":
        system = V2_SYSTEM_ZHO
        user_tpl = V2_USER_ZHO
        fewshot = V2_FEWSHOT_ZHO
    else:
        system = _with_language_rule(V2_SYSTEM_ENG, lang)
        user_tpl = V2_USER_ENG
        fewshot = ""  # ENG few-shot TBD

    def bin_func(v, a):
        return va_to_bin_labels_v2(v, a, lang=lang)

    return system, user_tpl, fewshot, bin_func
