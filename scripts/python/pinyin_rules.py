"""
Context rules applied after a model (or pinyin-pro) has read a sentence. Readings are numbered
(own-g2p spelling: lv4, er5, 5 = neutral tone). Each rule looks at one character in its sentence and
returns a reading, or None to leave it alone.

APP: popup-ocr's PinyinRules.kt (得 děi, 调 tiáo, 着 zhe, 曝 bào, 於 yú, 大 after pinyin-pro's dài),
ported as is.
NEW: rules for own-g2p-v5's errors. Written only from the dev set and the "A" half of the everyday
test (eval_rules.py), so that the "B" half, CPP test and CVTE test measure them on unseen text.
"""

import re

PRONOUNS = "我你他她它咱"
DEI_BEFORE = PRONOUNS + "们就还也都总可必又全准"
DEI_BEFORE_2 = {"一定", "肯定", "迟早", "大概", "可能", "恐怕", "真的", "现在"}
NOT_DEI_AFTER = "#到出知以了很太多好不住起过奖分益失主罪胜手意宠力当体逞悉亏，。？！"
SETTING = re.compile("温度|频道|声音|音量|亮度|空调")
NUMBER_START = set("零一二三四五六七八九十两负中第频")
PUNCT = "，。？！、；：,.?!;:…—“”\"'（）()"


def ctx(t, i):
    prev = t[i - 1] if i > 0 else "#"
    nxt = t[i + 1] if i + 1 < len(t) else "#"
    return prev, nxt


def app_rule(t, i, current):
    c = t[i]
    prev, nxt = ctx(t, i)
    prev2 = t[max(0, i - 2):i]
    near = t[max(0, i - 6):i]
    if c == "得":
        if (prev in DEI_BEFORE or prev2 in DEI_BEFORE_2) and nxt not in NOT_DEI_AFTER:
            return "dei3"
    elif c == "调":
        if nxt in "至为成":
            return "tiao2"
        if nxt == "到" and (SETTING.search(near) or t[i + 2:i + 3] in NUMBER_START and t[i + 2:i + 3] != ""):
            return "tiao2"
        if nxt in "大小高低" and SETTING.search(near):
            return "tiao2"
    elif c == "着":
        if prev in "穿戴蒙拿抱握" and nxt not in ("装", "#") and nxt not in PUNCT and not (prev == "穿" and i >= 2 and t[i - 2] == "的"):
            return "zhe5"
    elif c == "曝":
        if nxt != "晒" and prev != "一":
            return "bao4"
    elif c == "於":
        return "yu2"
    elif c == "大":
        if current and current[:-1] == "dai" and nxt not in "夫王黄":
            return "da4"
    return None


# NEW: (name, compiled pattern with one group = the character, reading). Filled in from the A half and dev.
NEW = []


def new_rule(t, i, current):
    return None


def apply(text, readings, rules=("app",)):
    """Returns (new readings, [(index, old, new, rule name)])."""
    out, fired = list(readings), []
    if "app" in rules:
        for i in range(len(text)):
            r = app_rule(text, i, out[i])
            if r and r != out[i]:
                fired.append((i, out[i], r, "app:" + text[i]))
                out[i] = r
    if "new" in rules:
        for name, pat, reading in NEW:
            for m in pat.finditer(text):
                i = m.start(1)
                if out[i] != reading:
                    fired.append((i, out[i], reading, "new:" + name))
                    out[i] = reading
        for i in range(len(text)):
            r = new_rule(text, i, out[i])
            if r and r != out[i]:
                fired.append((i, out[i], r, "new:" + text[i]))
                out[i] = r
    return out, fired
