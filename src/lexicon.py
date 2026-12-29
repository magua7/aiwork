"""岗位相关性词表：把"网络工程 / 网络安全"岗位群与其他岗位区分开。

语料范围分三族：
  S 网络安全类   —— 渗透测试、安全运营、安全研发、数据安全、安全合规等；
  N 网络工程类   —— 网络工程师、网络运维、网络规划与实施等；
  O 运维/技术支持类 —— 系统运维、IT 支持、实施工程师等（网络工程专业毕业生的主要去向之一）。

证据强度分两级：STRONG 词（渗透、漏洞、等保……）基本只出现在网安语境；
WEAK 词（加密、风险评估、证书……）在汽车功能安全、金融风控等岗位里也很常见，不能单独作证。
词表只用于圈定语料范围，不参与技能抽取的评测。
"""
from __future__ import annotations

import re

CYBER_TITLE = [
    "网络安全", "信息安全", "网络空间安全", "安全工程师", "安全研发", "安全开发", "安全运营", "安全服务",
    "安服", "渗透", "攻防", "红队", "蓝队", "漏洞", "等保", "等级保护", "护网", "安全测试", "安全研究员",
    "数据安全", "云安全", "业务安全", "应用安全", "安全合规", "信息安全管理", "安全岗", "安全实习生",
    "安全算法", "安全产品", "反作弊", "风控", "内容安全", "终端安全", "安全技术", "威胁情报", "安全应急",
    "安全审计", "安全架构", "车联网安全", "安全测评", "安全评估", "安全咨询", "安全项目", "逆向",
    "代码审计", "安全研究", "密码", "隐私计算", "AI安全", "大模型安全",
    "智能终端安全", "隐私安全", "操作系统安全", "Agent安全", "安全系统开发", "安全软件",
]

NETWORK_TITLE = [
    "网络工程师", "网络运维", "网络管理员", "网络管理", "网络规划", "网络架构", "数据中心", "数据通信",
    "数通", "路由交换", "网络技术", "网络实施", "网络集成", "网络系统", "云运维", "网工", "基础网络",
    "网络建设", "网络工程", "网络研发", "网络维护", "网络设备", "高性能网络", "光和数据通信", "网络通信",
]

# 运维 / 技术支持类岗位的标题词。单独出现的 "IT" 两边不能紧跟字母，避免误中英文名里的字母组合。
OPS_TITLE_PATTERN = (
    r"运维|技术支持|系统管理|IT\s*(系统|支持|运维|工程师|服务|专员|管理|实习|硬件|BP|/)"
    r"|(?<![A-Za-z])IT(?![A-Za-z])|实施工程师|实施运维|系统集成|网管|桌面运维|云计算服务|系统支持"
    r"|信息技术(岗|专员|工程师)|系统工程师|SRE|IT\s*Operations?|Site Reliability"
)

# 标题里有这些词，说明岗位的主体是开发、测试或销售；即使正文提到很多安全词，也不算网安岗位。
OTHER_MARKER_PATTERN = (
    r"开发工程师|研发工程师|软件开发|软件测试|测试工程师|测试开发|销售|售前|产品经理|运营|算法工程师"
    r"|设计师|架构师|数据分析师|编辑|主播|销售工程师"
)

# 产品、销售、采购、职能类岗位：无论正文如何都不属于网工/网安语料。"安全运营/网络运营"里的"运营"不算。
HARD_EXCLUDE_PATTERN = (
    r"产品经理|产品运营|产品策划|销售|营销|商务经理|采购|物料计划|客服|编辑|主播|策划|财务|会计|法务"
    r"|人力|运营策划|宣发|(?<![安全网络数据业务内容])运营(?!维)"
)

CYBER_STRONG = [
    "网络安全", "信息安全", "网络空间安全", "渗透测试", "渗透", "漏洞", "攻防", "红队", "蓝队", "蓝军",
    "红军", "等保", "等级保护", "护网", "安全运营", "SOC", "应急响应", "入侵检测", "入侵防御", "IDS",
    "IPS", "防火墙", "WAF", "态势感知", "威胁情报", "恶意", "木马", "逆向", "代码审计", "SQL注入", "XSS",
    "提权", "后门", "溯源", "安全加固", "基线核查", "CTF", "Burp", "Nmap", "Metasploit", "Cobalt Strike",
    "AWVS", "nessus", "奇安信", "绿盟", "深信服", "启明星辰", "安恒", "长亭", "天融信", "山石", "数据安全",
    "云安全", "容器安全", "零信任", "反作弊", "业务安全", "终端安全", "EDR", "XDR", "SIEM", "攻击者",
    "攻击链", "供应链安全", "安全研发", "安全开发", "安全服务", "驻场", "安服", "大模型安全", "AI安全",
    "提示词注入", "网安", "网络安全法", "数据安全法", "隐私计算", "车联网安全", "工控安全", "安全研究员",
    "攻防演练", "红蓝对抗", "网络测绘", "空间测绘", "蜜罐", "病毒",
]

CYBER_WEAK = [
    "风险评估", "隐私", "密码学", "安全审计", "ISO27001", "身份认证", "访问控制", "加密", "解密", "风控",
    "内容安全", "安全设备", "安全策略", "资产梳理", "安全合规", "安全测试", "越狱", "脱敏", "密钥",
    "证书", "个人信息保护", "安全体系", "安全管理",
]

# 只含"网络本体"的词，用来判断网络工程相关性
CORE_NETWORK_TEXT = [
    "路由器", "交换机", "路由协议", "OSPF", "BGP", "TCP/IP", "网络协议", "网络架构", "网络设备", "组网",
    "局域网", "广域网", "无线网络", "HCIA", "HCIP", "HCIE", "CCNA", "CCNP", "CCIE", "H3C", "思科",
    "综合布线", "网络维护", "网络故障", "网络优化", "VLAN", "网络工程", "网络运维", "网络管理员", "网络管理",
    "网络技术", "网络规划", "网络建设", "网络工程师", "路由交换", "网络实施", "网络集成", "数据中心网络",
    "交换机配置", "网络排障", "数通", "网管系统", "网络调试", "网络系统", "无线网络",
]

# 运维岗位的"基础设施"证据词
INFRA_TEXT = [
    "服务器", "云平台", "云计算", "数据中心", "虚拟化", "Linux", "K8s", "Kubernetes", "Docker", "容器",
    "数据库", "中间件", "网络", "系统部署", "系统维护", "机房", "存储", "虚拟机", "OpenStack", "VMware",
    "Windows", "运维", "监控", "交换机", "路由器", "防火墙", "云服务", "云主机", " Shell ",
    "可用性", "sla", "网关", "server", "servers", "cloud", "network", "infrastructure", "linux", "windows",
    "office 365", "o365", "active directory", "desktop", "laptop", "troubleshoot", "data center", "itil",
    "virtualization", "kubernetes", "docker", "incident", "release", "deployment",
]

OFFTOPIC_TITLE = [
    "安检", "功能安全", "电池安全", "热安全", "整车安全", "消防安全", "生产安全", "食品安全", "EHS",
    "安全员", "安全总监", "安全管理员", "安全管理", "施工安全", "安全驾驶", "药品安全", "医疗安全",
    "职业健康", "劳动安全", "安全环保", "HSE", "飞行安全", "航空安全", "矿山安全", "化学品安全",
    "自动驾驶", "智驾", "智能驾驶", "车辆安全", "交通安全", "汽车", "整车", "消防", "施工", "建筑",
]

# "安全管理"单独出现在标题里通常是 EHS 岗位；"信息安全/网络安全/数据安全管理"才是网安
_SECURITY_MANAGER_IT = re.compile(r"(信息|网络|数据|云|应用|终端|AI|大模型)安全管理")


def _compile(terms: list[str]) -> re.Pattern:
    """纯英文缩写两侧加字母边界，避免 IPS 误中 eclipse、SOC 误中 socket 之类。"""
    parts = []
    for t in sorted(set(terms), key=len, reverse=True):
        if re.fullmatch(r"[A-Za-z0-9/\- ]+", t) and t.strip():
            parts.append(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])")
        else:
            parts.append(re.escape(t))
    return re.compile("|".join(parts), re.IGNORECASE)


CYBER_TITLE_RE = _compile(CYBER_TITLE)
NETWORK_TITLE_RE = _compile(NETWORK_TITLE)
OPS_TITLE_RE = re.compile(OPS_TITLE_PATTERN, re.I)
OTHER_MARKER_RE = re.compile(OTHER_MARKER_PATTERN)
HARD_EXCLUDE_RE = re.compile(HARD_EXCLUDE_PATTERN)
CYBER_STRONG_RE = _compile(CYBER_STRONG)
CYBER_WEAK_RE = _compile(CYBER_WEAK)
CORE_NETWORK_TEXT_RE = _compile(CORE_NETWORK_TEXT)
INFRA_TEXT_RE = _compile(INFRA_TEXT)
OFFTOPIC_TITLE_RE = _compile(OFFTOPIC_TITLE)


def offtopic_title(title: str) -> bool:
    """标题是否属于非 IT 的"安全/网络"岗位（安检、功能安全、消防安全等）。"""
    if not title:
        return False
    if _SECURITY_MANAGER_IT.search(title):
        return False
    return bool(OFFTOPIC_TITLE_RE.search(title))


def relevance(title: str, text: str) -> tuple[str, str]:
    """判断岗位属于哪一族，返回 (S/N/O 或空串, 依据)。

    S 网络安全：标题含网安词（或带"安全"）且正文有证据；或强证据 ≥3；或强证据 ≥2 且弱证据 ≥2。
                标题是开发/测试类岗位时，后两条不适用。
    N 网络工程：标题含网络词且正文有网络本体词；或网络本体词 ≥2（运维类标题需 ≥3）。
    O 运维/技术支持：标题含运维/技术支持词，且正文基础设施词 ≥2。
    产品、销售、采购、职能类标题一律不进语料；非 IT 的"安全"岗位（安检、功能安全等）需强证据 ≥3。
    """
    if HARD_EXCLUDE_RE.search(title):
        return "", "产品/销售/采购/职能类岗位"
    title_cyber = bool(CYBER_TITLE_RE.search(title)) or ("安全" in title and not offtopic_title(title))
    title_net = bool(NETWORK_TITLE_RE.search(title))
    ops_title = bool(OPS_TITLE_RE.search(title))
    other = bool(OTHER_MARKER_RE.search(title)) and not title_cyber
    strong = {m.lower() for m in CYBER_STRONG_RE.findall(text)}
    weak = {m.lower() for m in CYBER_WEAK_RE.findall(text)}
    core_net = {m.lower() for m in CORE_NETWORK_TEXT_RE.findall(text)}
    infra = {m.lower() for m in INFRA_TEXT_RE.findall(text)}
    evidence = f"强证据{len(strong)} 弱证据{len(weak)} 网络本体{len(core_net)} 基础设施{len(infra)}"

    if offtopic_title(title):
        if len(strong) >= 3:
            return "S", "标题为非 IT 安全岗位但网安强证据≥3; " + evidence
        return "", "非 IT 安全岗位; " + evidence
    if (title_cyber and (strong or len(weak) >= 2)) or (not other and (len(strong) >= 3 or (len(strong) >= 2 and len(weak) >= 2))):
        return "S", "网络安全; " + evidence
    if (title_net and core_net) or len(core_net) >= 3 or (len(core_net) >= 2 and not ops_title):
        return "N", "网络工程; " + evidence
    if ops_title and len(infra) >= 2:
        return "O", "运维/技术支持且基础设施词≥2; " + evidence
    return "", "网工/网安证据不足; " + evidence


def title_suggests_scope(title: str) -> bool:
    """标题里是否有网工/网安/运维类词。用于采集时决定是否值得再请求一条详情。"""
    return bool(CYBER_TITLE_RE.search(title) or NETWORK_TITLE_RE.search(title) or OPS_TITLE_RE.search(title))
