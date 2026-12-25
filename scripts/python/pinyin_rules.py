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


# NEW: (name, pattern with one group = the character, reading). Written from v5's errors on dev and
# half A of the everyday test; each is a general collocation, not a sentence of those sets.
_NEW = [
    # 少林(寺) shào; not 减少林地, 多少林木
    ("少林", r"(?<![多减缺稀很])(少)林", "shao4"),
    # 长期 长年 长久 长远 cháng; not 队长期待, 成长年代
    ("长期", r"(?<![成生增助家校班部局处股首兄师酋族市省县镇乡村队院所组科厅董社署站会团营连排军机舰船区])(长)(?:期|年|久|远)", "chang2"),
    # 长得 长高 长胖 长满 zhǎng
    ("长得", r"(?<![身细瘦冗修狭漫延拉])(长)(?:得|高|胖|满)", "zhang3"),
    # 重重地 zhòngzhòng de (重重困难 keeps chóng)
    ("重重地1", r"(重)重地", "zhong4"),
    ("重重地2", r"重(重)地", "zhong4"),
    # 国开行, 药行, 商行, 车行 (shop): háng; not 车行驶, 车行道
    ("X行", r"(?:国开|药|商|车|琴|粮|珠宝|电器)(行)(?![驶走动为进人程道李])", "hang2"),
    # 挨骂 挨打 挨批 挨揍 挨整 挨饿 挨冻 挨罚 挨训 挨宰 挨刀 挨针 挨踢...: ái
    ("挨骂", r"(挨)(?:了|过)?(?:[我你他她它]的?|老师|父母|爸爸|妈妈|爸妈|家长|领导|别人|人家)?(?:骂|打|批|揍|整|饿|冻|罚|训|宰|刀|针|踢|板子|耳光|鞭|咬|处分|枪)", "ai2"),
    # 教你 教她...: jiāo; not 请教你, 指教
    ("教+人", r"(?<![请指领求赐管调说受家助宗])(教)(?=[我你他她它])", "jiao1"),
    # 中奖 中头奖 中大奖 中标 中签 中一注: zhòng
    ("中奖", r"(?<![其之当集空心家手眼水途期月年高初居正暗])(中)(?:了)?(?:奖|头奖|大奖|标|签|得?一注)", "zhong4"),
    # 射中 打中 击中 选中 看中 猜中 命中 考中 刺中 相中: zhòng; not 打中国, 看中央
    ("V中", r"(?:射|打|击|选|看|猜|命|考|刺|砸|踢|投|押|相)(中)(?!国|华|间|心|央|部|文|方|医|学|小|级|东|西|南|北|期|旬|层|年|午|外|式|餐|药|超|山|铁|共|美|日|俄|欧|非|甲|乙|场|路|线|产|等|号|队)", "zhong4"),
    # 其次为 分别为 依次为 多为 均为 即为 则为 亦为 实为 原为 仍为 乃为: wéi
    ("X为", r"(?:其次|分别|依次|大多|多|均|皆|仍|即|则|乃|实|亦|原|应|竟|主要|首先|最后|大都|全|改|更名|译|视|称)(为)(?!了|什么|何|之|此|啥|谁|你|我|他|她)", "wei2"),
    # 未还 没还 不还 偿还 归还 退还 + 上/清/款/钱/贷/债/给: huán
    ("还钱", r"(?<=[未没不偿归退交欠清])(还)(?=[上清款钱贷债给])", "huan2"),
    # 两只 五只 几只 每只 + noun: zhī; not 只是, 只有, 只要...
    ("N只", r"(?<=[二三两四五六七八九十几每百千万数])(只)(?![是有要能好得会不在可需剩见顾怕想说因管限])", "zhi1"),
    # 好客 hàokè; not 好客人, 好客户
    ("好客", r"(好)客(?![人户服车栈房])", "hao4"),
    # 劲舞 劲敌 劲旅 劲爆 劲风 劲松 劲射 劲拔: jìng
    ("劲X", r"(劲)(?:舞|敌|旅|爆|风|松|草|射|拔)", "jing4"),
    # 背着我偷 / 背着你做: bèi ("behind one's back")
    ("背着人做", r"(背)着[我你他她们父母老婆老公家人]{1,3}(?:偷|做|干|跟|和|与|去|在|搞|找|说|藏|买|喝|吃|抽|玩|私)", "bei4"),
    # 圣塞巴斯蒂安: sài (transliteration)
    ("塞巴斯", r"(塞)巴斯", "sai4"),
    # A 比 B 要好 / 要好于 / 要高于: yào
    ("要X于", r"(要)(?=[好高低大小多少快慢强弱][于些得])", "yao4"),
    ("比…要", r"比[^，。！？、]{1,12}(要)(?=[好高低大小多少快慢强弱长短重轻])", "yao4"),
    # 调降 调升 调高 调低 调整 调价 调控 调解 调和 调节 调试 调休: tiáo; not 声调高, 音调低
    ("调X", r"(?<![声音语腔曲色格基论低高单情笔老强协步小主变])(调)(?:降|升|高|低|整|价|控|解|和|节|试|休|剂|皮)", "tiao2"),
    # 混小子 混蛋 混球: hún
    ("混蛋", r"(混)(?:小子|蛋|球)", "hun2"),
    # 处于 处在 处理 处置 处罚 处分 处境 处世 处事: chǔ; not 之处在于, 何处在
    ("处于", r"(?<![之何此彼别各到远深好坏难妙痛错用高低暗明近某无多几等办总学部科局股室患聚落绝益长短住去])(处)(?:于|在|理|置|罚|分|境|世|事)", "chu3"),
    # 无处 何处 到处 各处 此处 深处 远处 好处 益处 难处 住处 去处 用处...: chù (not 到处理, 好处理)
    ("X处", r"(?:无|何|到|各|此|彼|别|深|远|高|低|暗|妙|益|难|痛|住|去|用|近|某|之|声|长|短|好|坏|错|患)(处)(?!理|置|罚|分|女|世|事|决|方|于)", "chu4"),
    # 吐槽 tǔcáo; 目不转睛 zhuǎn; 参差 cēncī; 扎染 zā; 一哄而上 hòng; 一炮而红 pào; 秘鲁 Bì
    ("吐槽", r"(吐)槽", "tu3"),
    ("转睛", r"(转)睛", "zhuan3"),
    ("参差1", r"(参)差", "cen1"),
    ("参差2", r"参(差)", "ci1"),
    ("扎染", r"(扎)染", "za1"),
    ("一哄而", r"一(哄)而", "hong4"),
    ("一炮而红", r"一(炮)而红", "pao4"),
    ("秘鲁", r"(秘)鲁", "bi4"),
    # 任女士 任先生 任老师 任总...: the surname Rén; not 担任老师, 出任总经理
    ("任+称呼", r"(?<![担出兼继就上离胜现前新首历升调留主责委信放聘再连曾已不可连胜专])(任)(?=女士|先生|小姐|某|姓|老师|总(?!统|理|经理|裁|监)|董(?!事)|教授)", "ren2"),
    # 上当 上你的当: dàng; 适当 恰当 妥当 失当 稳当: dàng
    ("上当", r"上(?:[我你他她它人]的)?(当)(?![选时然地天年中作做成上局兵官家面下初今前代即场兵])", "dang4"),
    ("适当", r"(?:适|恰|妥|稳|失|停)(当)", "dang4"),
    # 冲着我 冲着你: chòng
    ("冲着", r"(冲)着(?=[我你他她它们这那])", "chong4"),
    # 待在 待着 待一会儿: dāi; not 等待着, 期待在
    ("待在", r"(?<![等期对接款招优善虐看有亟以留坐相静虚厚宽礼慢交担])(待)(?=在|着|一会|会儿)", "dai1"),
    # 累坏 累死 累垮 累倒 累趴 累瘫 累病 累得 累极: lèi; not 积累, 连累
    ("累坏", r"(?<![积连劳拖牵日危累])(累)(?=坏|死|垮|倒|趴|瘫|病|得|极)", "lei4"),
    # 干部 干活 干事 干嘛 干啥 干吗 干掉 干架 干警 干线 干道 干将 干劲 干坏事: gàn; not 饼干部分
    ("干X", r"(?<![饼晒烘风吹擦烤若相豆肉鱼笋菜果口舌唇焦枯外树骨天井江河栏阑])(干)(?:部|活|事|嘛|啥|吗|掉|架|警|线|道|将|劲|坏事|什么)", "gan4"),
    # 理发 头发 白发 长发 短发 烫发 染发 洗发 护发 美发 剪发: fà; 发型 发艺 发廊 发丝 发质 发际...: fà
    ("X发", r"(?:理|毛|头|白|黑|长|短|削|烫|染|假|鬓|须|美|护|洗|束|剪|卷|秀|金|银)(发)(?!现|生|展|明|布|表|出|动|行|起|射|放|言|货|电|财|病|酵|育|达|作|挥|觉|热|光|源|声|票|送|给|帖|件|包|音|证|售|单|奖|难|狂|愁|呆|麻|胖|福|家|迹|球|令|号|奋|力|扬|掘|配|改|觉|稿|文|信|誓|问|笑|火|怒|抖|飙|疯|威|话|帖|烧|炎|胀|霉)", "fa4"),
    ("发X", r"(发)(?:艺|廊|型|丝|髻|夹|胶|蜡|梢|根|质|量|际|辫|饰)", "fa4"),
    # 拉杆 驾驶杆 操纵杆 箭杆 摇杆 笔杆 枪杆 烟杆 球杆 秤杆 杠杆 侧杆: gǎn
    ("X杆", r"(?:拉|驾驶|箭|操纵|摇|笔|枪|烟|球|秤|杠|侧|撑|钓鱼|连)(杆)", "gan3"),
    # 淋病 淋菌 lìn
    ("淋菌", r"(淋)(?:菌|病|球菌)", "lin4"),
]
NEW = [(n, re.compile(p), r) for n, p, r in _NEW]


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
