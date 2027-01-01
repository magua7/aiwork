"""10 个合成口味画像（作者写的“用户偏好”文本 + 结构化约束），用于推荐方法的对照实验。
结构化字段是“属性真值”的依据：预算上限、忌口 / 必须满足项、想吃的场景、口味权重（对应 tastes.DIMS）。"""

PERSONAS = [
    {"id": "P01", "name": "学生党·怕辣·预算25", "query": "我是学生，预算 25 块以内，不太能吃辣，想吃点实在的本地小吃，管饱就行。",
     "budget": 25, "avoid": ["辣"], "taste": {"咸鲜": 0.6, "面食": 0.8, "肉食": 0.5, "辣": -0.8}, "meals": ["正餐", "早餐", "零食"], "halal": False, "authentic": 0.3, "tourist": False},
    {"id": "P02", "name": "嗜辣夜宵·预算40", "query": "晚上想出来吃点夜宵，爱吃辣，越香越辣越好，预算 40 元以内。",
     "budget": 40, "avoid": [], "taste": {"辣": 1.0, "麻": 0.4, "油腻": 0.3, "咸鲜": 0.4}, "meals": ["夜宵"], "halal": False, "authentic": 0.3, "tourist": False},
    {"id": "P03", "name": "灌汤包朝圣·预算60", "query": "第一次来开封，想吃最正宗的开封灌汤包，皮薄馅多汤汁足的那种，人均 60 以内。",
     "budget": 60, "avoid": [], "taste": {"汤水": 1.0, "咸鲜": 0.6, "面食": 0.8, "肉食": 0.5}, "meals": ["正餐", "早餐"], "halal": False, "authentic": 0.7, "tourist": True, "must_dish": ["guantangbao"]},
    {"id": "P04", "name": "早餐汤馆·预算20", "query": "想喝一碗本地人常喝的汤当早餐：羊肉汤、驴肉汤或者胡辣汤都行，预算 20 元以内。",
     "budget": 20, "avoid": [], "taste": {"汤水": 1.0, "咸鲜": 0.6, "辣": 0.3, "肉食": 0.5}, "meals": ["早餐"], "halal": False, "authentic": 0.8, "tourist": False, "must_dish": ["yangroutang", "luroutang", "hulaotang", "siweicai"]},
    {"id": "P05", "name": "甜食控·预算30", "query": "喜欢甜食和甜品：杏仁茶、花生糕、江米甜酒、冰糖梨水这一类，预算 30 元。",
     "budget": 30, "avoid": [], "taste": {"甜": 1.0, "甜点": 1.0, "汤水": 0.3, "软糯": 0.3, "辣": -0.8}, "meals": ["零食", "甜品", "夜宵", "伴手礼"], "halal": False, "authentic": 0.4, "tourist": False, "must_dish": ["xingrencha", "huashengao", "jiangmitianjiu", "bingtanglishui", "hongshuni"]},
    {"id": "P06", "name": "带父母吃豫菜·预算120", "query": "带爸妈吃一顿开封豫菜正餐，人均 120 以内，要能坐得住，不要太辣，最好有鲤鱼焙面这类大菜。",
     "budget": 120, "avoid": ["辣"], "taste": {"咸鲜": 0.6, "汤水": 0.4, "肉食": 0.5, "甜": 0.3, "面食": 0.3, "辣": -0.8}, "meals": ["正餐"], "halal": False, "authentic": 0.6, "tourist": True, "must_dish": ["liyu_peimian", "taosibao", "qingtang_dongporou"]},
    {"id": "P07", "name": "清真饮食·预算50", "query": "我是回族，只吃清真（不吃猪肉），预算 50 元，爱吃牛羊肉和汤。",
     "budget": 50, "avoid": ["猪肉"], "taste": {"汤水": 0.8, "肉食": 0.7, "咸鲜": 0.5}, "meals": ["早餐", "正餐"], "halal": True, "authentic": 0.7, "tourist": False},
    {"id": "P08", "name": "不吃内脏·爱吃肉·预算60", "query": "爱吃肉，但内脏一律不吃（羊双肠、驴板肠这些不要），预算 60。",
     "budget": 60, "avoid": ["内脏"], "taste": {"肉食": 1.0, "咸鲜": 0.5, "油腻": 0.3}, "meals": ["正餐", "夜宵"], "halal": False, "authentic": 0.4, "tourist": False},
    {"id": "P09", "name": "本地老饕·老味道·预算50", "query": "开封本地人，想吃老字号和苍蝇馆子，不要景区和网红店，预算 50。",
     "budget": 50, "avoid": [], "taste": {"咸鲜": 0.4, "面食": 0.4, "汤水": 0.4, "肉食": 0.4}, "meals": ["早餐", "正餐", "夜宵"], "halal": False, "authentic": 1.0, "tourist": False},
    {"id": "P10", "name": "伴手礼·预算100", "query": "要买点开封特产带回去送人：花生糕、桶子鸡、酱菜这类，预算 100 元以内，要拿得出手。",
     "budget": 100, "avoid": [], "taste": {"甜": 0.4, "酥脆": 0.4, "咸鲜": 0.3}, "meals": ["伴手礼"], "halal": False, "authentic": 0.6, "tourist": True, "must_dish": ["huashengao", "tongziji", "jianghongluobo", "wuxiang_doufugan"], "category": ["特产"]},
]

# 店里的“忌口”词（按招牌菜 / 店名 / 品类判断）——与 tastes.AVOID_TERMS 配合
AVOID_EXTRA = {"羊肉": ["羊汤", "羊肉汤", "羊双肠", "羊蹄", "羊脑", "羊肉炕馍", "炕馍"]}
