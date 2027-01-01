"""口味属性表（作者整理）：15 个口味 / 口感维度（0–3）与适用场景。
菜品属性用于：店铺口味画像（按招牌菜汇总）、个性化匹配的“属性真值”（对照实验里作为不依赖模型的参考标注）。
"""

DIMS = ["辣", "甜", "咸鲜", "酸", "麻", "油腻", "酥脆", "软糯", "筋道", "汤水", "肉食", "面食", "素食", "甜点", "冰凉"]

# key: {dim: level}, meals: 场景集合（早餐/正餐/夜宵/伴手礼/零食）, 说明
DISH_TASTE = {
    "guantangbao": {"咸鲜": 2, "汤水": 3, "面食": 2, "肉食": 2, "油腻": 1, "软糯": 1, "筋道": 1, "酥脆": 0, "辣": 0, "甜": 0}, 
    "guotie": {"咸鲜": 2, "油腻": 2, "酥脆": 2, "面食": 2, "肉食": 2, "汤水": 0, "辣": 0, "甜": 0},
    "tongziji": {"咸鲜": 2, "油腻": 1, "肉食": 3, "筋道": 2, "酥脆": 1, "面食": 0, "辣": 0, "甜": 0},
    "yangrou_kangmo": {"咸鲜": 2, "油腻": 3, "酥脆": 1, "肉食": 3, "面食": 2, "软糯": 1, "辣": 1},
    "chaoliangfen": {"辣": 1, "咸鲜": 2, "油腻": 2, "软糯": 3, "素食": 1, "面食": 0, "甜": 0},
    "huangmenyu": {"咸鲜": 2, "油腻": 1, "肉食": 2, "汤水": 1, "酥脆": 1, "辣": 0, "甜": 0},
    "xingrencha": {"甜": 3, "汤水": 3, "软糯": 2, "素食": 2, "甜点": 3, "辣": 0, "咸鲜": 0},
    "jiangmitianjiu": {"甜": 3, "汤水": 2, "甜点": 2, "素食": 1, "辣": 0},
    "bingtanglishui": {"甜": 3, "汤水": 3, "冰凉": 1, "甜点": 2, "素食": 2, "辣": 0},
    "shuangmahuoshao": {"咸鲜": 1, "酥脆": 3, "面食": 3, "甜": 1, "油腻": 2, "辣": 0},
    "huashengao": {"甜": 3, "酥脆": 2, "软糯": 1, "甜点": 3, "素食": 1, "辣": 0},
    "zhimazhongzhongchi": {"咸鲜": 2, "酥脆": 3, "肉食": 2, "油腻": 2, "辣": 0, "面食": 0},
    "liyu_peimian": {"酸": 1, "甜": 3, "咸鲜": 2, "酥脆": 2, "肉食": 2, "油腻": 2, "面食": 1, "辣": 0},
    "taosibao": {"咸鲜": 3, "肉食": 3, "汤水": 1, "油腻": 1, "面食": 0, "辣": 0, "甜": 0},
    "qingtang_dongporou": {"咸鲜": 2, "油腻": 2, "肉食": 3, "汤水": 1, "甜": 1, "辣": 0, "面食": 0},
    "zhabakuai": {"咸鲜": 2, "酥脆": 2, "肉食": 3, "油腻": 2, "辣": 0, "面食": 0},
    "bianjing_kaoya": {"咸鲜": 2, "油腻": 2, "酥脆": 2, "肉食": 3, "甜": 1, "面食": 0},
    "guotie_doufu": {"咸鲜": 2, "油腻": 2, "酥脆": 2, "肉食": 1, "素食": 1, "汤水": 1, "辣": 0},
    "jianpa_qingyu": {"咸鲜": 2, "油腻": 1, "肉食": 2, "汤水": 1, "酸": 1, "辣": 0, "甜": 0},
    "hongshuni": {"甜": 3, "软糯": 3, "甜点": 3, "素食": 1, "油腻": 1, "辣": 0},
    "zhazisurou": {"咸鲜": 2, "酥脆": 3, "肉食": 3, "油腻": 2, "辣": 0, "面食": 0},
    "siweicai": {"咸鲜": 2, "汤水": 3, "肉食": 2, "软糯": 1, "辣": 1, "面食": 0},
    "yangroutang": {"咸鲜": 2, "汤水": 3, "肉食": 2, "辣": 1, "油腻": 1, "面食": 1},
    "luroutang": {"咸鲜": 2, "汤水": 3, "肉食": 2, "辣": 1, "油腻": 1, "面食": 1},
    "hulaotang": {"辣": 2, "麻": 1, "咸鲜": 2, "汤水": 3, "面食": 0, "肉食": 1, "酸": 1},
    "yangrou_huimo": {"咸鲜": 2, "汤水": 2, "肉食": 2, "面食": 3, "辣": 1, "软糯": 2},
    "huimian": {"咸鲜": 2, "汤水": 3, "面食": 3, "筋道": 2, "肉食": 1, "辣": 1},
    "dabaozi": {"咸鲜": 2, "面食": 2, "肉食": 2, "汤水": 1, "油腻": 1, "辣": 0, "甜": 0},
    "juanfen": {"咸鲜": 2, "软糯": 2, "辣": 1, "油腻": 1, "素食": 1, "面食": 1},
    "xigua": {"甜": 3, "冰凉": 3, "素食": 3, "甜点": 1, "辣": 0},
    "wuxiang_doufugan": {"咸鲜": 2, "素食": 2, "筋道": 2, "辣": 1, "面食": 0, "甜": 0},
    "chenliu_doufugun": {"咸鲜": 1, "素食": 2, "汤水": 1, "软糯": 2, "面食": 0, "辣": 0},
    "jianghongluobo": {"咸鲜": 2, "甜": 1, "酸": 1, "酥脆": 1, "素食": 2, "辣": 0, "面食": 0},
    "qixian_dasuan": {"辣": 2, "咸鲜": 1, "素食": 2, "辣": 2},
    "lankao_migua": {"甜": 3, "冰凉": 1, "素食": 2, "甜点": 1, "辣": 0},
    "kaifeng_huasheng": {"酥脆": 2, "甜": 1, "素食": 2, "零食": 1, "辣": 0, "面食": 0},
}

DISH_MEALS = {
    "guotie": ["正餐", "夜宵"], "guantangbao": ["正餐", "早餐"], "tongziji": ["正餐", "伴手礼"], "yangrou_kangmo": ["夜宵", "正餐"],
    "chaoliangfen": ["夜宵"], "huangmenyu": ["夜宵", "正餐"], "xingrencha": ["夜宵", "甜品"], "jiangmitianjiu": ["夜宵"], "bingtanglishui": ["夜宵"],
    "shuangmahuoshao": ["早餐", "零食"], "huashengao": ["伴手礼", "零食"], "liyu_peimian": ["正餐"], "taosibao": ["正餐"], "qingtang_dongporou": ["正餐"],
    "zhabakuai": ["正餐"], "bianjing_kaoya": ["正餐"], "guotie_doufu": ["正餐"], "jianpa_qingyu": ["正餐"], "hongshuni": ["正餐", "甜品"],
    "zhazisurou": ["正餐"], "siweicai": ["早餐", "正餐"], "yangroutang": ["早餐", "正餐"], "luroutang": ["早餐", "正餐"], "hulaotang": ["早餐"],
    "yangrou_huimo": ["正餐"], "huimian": ["正餐"], "dabaozi": ["早餐", "正餐"], "juanfen": ["夜宵"], "xigua": ["零食"], "wuxiang_doufugan": ["伴手礼", "零食"],
    "chenliu_doufugun": ["正餐"], "jianghongluobo": ["伴手礼"], "qixian_dasuan": ["伴手礼"], "lankao_migua": ["伴手礼"], "kaifeng_huasheng": ["伴手礼", "零食"],
}

# 菜名关键词 → 菜品 key（用于从店名 / 招牌菜反查）
KEYWORDS = [
    ("灌汤包", "guantangbao"), ("小笼包", "guantangbao"), ("小笼灌汤", "guantangbao"), ("锅贴", "guotie"), ("桶子鸡", "tongziji"),
    ("羊肉炕馍", "yangrou_kangmo"), ("炕馍", "yangrou_kangmo"), ("炒凉粉", "chaoliangfen"), ("凉粉", "chaoliangfen"), ("黄焖鱼", "huangmenyu"),
    ("杏仁茶", "xingrencha"), ("江米甜酒", "jiangmitianjiu"), ("梨水", "bingtanglishui"), ("双麻火烧", "shuangmahuoshao"), ("火烧", "shuangmahuoshao"),
    ("花生糕", "huashengao"), ("鲤鱼焙面", "liyu_peimian"), ("焙面", "liyu_peimian"), ("套四宝", "taosibao"), ("东坡肉", "qingtang_dongporou"),
    ("炸八块", "zhabakuai"), ("烤鸭", "bianjing_kaoya"), ("锅贴豆腐", "guotie_doufu"), ("青鱼", "jianpa_qingyu"), ("红薯泥", "hongshuni"),
    ("紫酥肉", "zhazisurou"), ("四味菜", "siweicai"), ("烩菜", "siweicai"), ("羊双肠", "yangroutang"), ("羊肉汤", "yangroutang"), ("羊汤", "yangroutang"),
    ("驴肉", "luroutang"), ("胡辣汤", "hulaotang"), ("烩馍", "yangrou_huimo"), ("烩面", "huimian"), ("包子", "dabaozi"), ("扣碗", "dabaozi"),
    ("卷粉", "juanfen"), ("西瓜", "xigua"), ("豆腐干", "wuxiang_doufugan"), ("豆腐棍", "chenliu_doufugun"), ("酱菜", "jianghongluobo"),
    ("酱红萝卜", "jianghongluobo"), ("大头菜", "jianghongluobo"), ("大蒜", "qixian_dasuan"), ("蜜瓜", "lankao_migua"), ("花生", "kaifeng_huasheng"),
    ("麻花", "kaifeng_huasheng"), ("糖糕", "hongshuni"), ("枣糕", "hongshuni"), ("鸡血汤", None), ("牛肉汤", "yangroutang"), ("烧饼", "shuangmahuoshao"),
]

MEALS = ["早餐", "正餐", "夜宵", "伴手礼", "零食", "甜品"]

# 忌口 / 偏好关键词（用于硬约束过滤）
AVOID_TERMS = {
    "羊肉": ["羊肉", "羊汤", "羊双肠", "羊蹄", "羊脑", "羊杂", "炕馍"],
    "内脏": ["羊双肠", "羊蹄", "羊脑", "羊杂", "牛鞭", "驴板肠", "板肠", "肥肠", "肚", "腰子", "外腰", "血", "肝", "肺", "肠"],
    "猪肉": ["猪肉", "大肉", "鲜肉", "灌汤", "小笼", "包子", "扣碗", "肘子", "腐乳肉", "芥菜肉", "烧猪皮", "排骨", "酥肉", "丸子"],
    "辣": ["辣", "胡辣汤", "辣椒", "麻辣"],
    "甜": ["甜", "糖", "糕", "饼", "茶", "梨水", "西瓜", "蜜瓜"],
    "牛羊肉": ["羊肉", "牛肉", "羊", "驴肉", "牛"],
}


def dish_key_of(text: str) -> list[str]:
    """从一段文字（菜名 / 店名 / 招牌菜）里识别菜品 key 列表。"""
    out = []
    for kw, key in KEYWORDS:
        if kw in text and key and key not in out:
            out.append(key)
    return out
