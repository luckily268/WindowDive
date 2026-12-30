"""Cheap user-only routing hints for the Windows session.

These hints control cost and when to verify. They never authorize an operation.
When evidence is inconclusive the first action model can still ask or escalate.
"""
from dataclasses import dataclass
import re
import unicodedata


# Keep literal payloads out of intent detection. Execute the untouched original.
_LITERAL = re.compile(
    r'“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"|'
    r"(?<![a-z])'[^'\n]*'|\x60[^\x60\n]*\x60|https?://[^\s,，。；;]+|"
    r"(?P<verb>(?:请|帮我|请帮我)?(?:打开|下载|导出|提交|生成|删除|发送|保存|覆盖|比较|对比|比对|核对|核验|检查|读取|合并))?"
    r"[\w.-]{1,240}\.(?:xlsx?|docx?|pptx?|csv|pdf|txt|md|png|jpe?g)(?![a-z0-9])", re.I)
_HISTORY = re.compile(
    r"上次|之前|刚才|继续|偏好|习惯|常用|默认|记得|记住|以前|往常|照旧|平时|历史记录|"
    r"我的(?:资料|信息|名字|喜好|设置|习惯)|\b(?:usual|previous|continue|last time|my preferences)\b", re.I)
_ARCHIVE = re.compile(r"历史记录|回放|之前的截图|查看历史|recall history", re.I)
_DRAFT = re.compile(
    r"(?:我(?:自己|亲自|来)|由我(?:来)?)(?:再|来|手动)?(?:发|提交|发布|按回车)|"
    r"(?:不(?:要|用|能|许|得|准|必)?|别|禁止|勿|无需|暂缓|避免).{0,12}?(?:发(?:送|出|给|表)?|提交|回车|发布|确认下单)|"
    r"(?:只|仅).{0,6}(?:草稿|输入|填写|打字|起草)|留在(?:输入框|草稿)|"
    r"\b(?:do not|don't|never|without|no)\s+(?:send|submit|post|publish|press(?:ing)? enter)|\bdraft only\b", re.I)
_SUBMIT = re.compile(
    r"发送|发给|发消息|发出|转发|回复|发邮件|发微信|发到|发条|发个|给.{1,15}?发|提交|分享|发布|上传|"
    r"\b(?:send|reply|submit|share|post|publish|upload)\b", re.I)
_FINANCIAL = re.compile(r"转账|付款|支付|下单|购买|\b(?:pay|purchase|transfer)\b", re.I)
_DESTRUCTIVE = re.compile(r"永久删除|删除文件|卸载|覆盖|清空|\b(?:overwrite|delete|uninstall)\b", re.I)
_SENSITIVE = re.compile(
    "|".join((_SUBMIT.pattern, _FINANCIAL.pattern, _DESTRUCTIVE.pattern,
              r"保存|另存|存到|导出|写入|删除|移除|安装|授权|摄像头|\b(?:save|export|remove|install|camera|webcam)\b")), re.I)
_EXPLANATION = re.compile(
    r"^(?:请问|请|帮我)?(?:什么是|解释一下|介绍一下|为什么|如何理解|what is\b|explain\b)", re.I)
_SCREEN = re.compile(r"屏幕|当前|窗口|这个|这里|页面|截图|剪贴板|选中|所示|图[上中]|附件|"
                     r"\b(?:screen|selected|this|window|page|attachment)\b", re.I)
_SEQUENCE = re.compile(r"然后|之后|再把|并且|并[将把在保翻整发]|先.{1,60}再|接着|再(?:打开|搜索|点击|输入|复制|创建|导出|发)|\band then\b", re.I)
_SCOPE = re.compile(
    r"所有|全部|这些|多[个份张家页]|几份|(?<!第)(?:[两二三四五六七八九十2-9]|\d{2,6})[家份张页条个]|"
    r"按.{1,15}(?:日期|时间|大小|类别|名称)|\b(?:all|multiple|several)\b", re.I)
_BATCH = re.compile(r"批量|逐一|逐个|分别|每个|遍历|\b(?:each|batch)\b", re.I)
_DERIVE = re.compile(
    r"对账|比价|对比|比较|统计|算(?:出|一下)?总|求和|汇总|调研|分析|总结|排序|合并|筛选|"
    r"归档|去重|分类|重命名|核对|匹配|比对|汇整|拆分|找出|标记|按.{1,12}分组|"
    r"\b(?:compare|research|reconcile|summarize|aggregate|sort|deduplicate)\b", re.I)
_OUTPUT = re.compile(
    r"整理|制作|生成|做成|导出|写入|交付|保存到|另存|(?:做|创建|输出|新建).{0,6}(?:表格|Excel|报告|报表|工作簿)|"
    r"\b(?:generate|export|save as|create a workbook)\b", re.I)
_ACQUIRE = re.compile(r"搜索|查(?:找|询)?|收集|读取|下载|提取|识别|翻译|\b(?:search|collect|extract|translate)\b", re.I)
_GUI = re.compile(
    r"打开|关闭|切换|移动|滚动|点击|按下|输入|选中|最小化|最大化|拖动|向[上下](?!滚动)|"
    r"\b(?:open|close|click|type|scroll|switch|drag)\b", re.I)
_MULTIPLE_EFFECTS = re.compile(
    r"(?:打开|关闭|保存|删除|复制|发送|下载|创建|上传|截图|安装).{1,48}?"
    r"(?:[，,、]|然后|再|并|同时|还要).{0,8}?(?:打开|关闭|保存|删除|下载|创建|上传|截图)|"
    r"(?:查询|对比|查找|打开|关闭|下载|比较|合并|搜索|删除|核对).{1,24}?(?:和|以及|、).{1,24}")


@dataclass(frozen=True)
class Route:
    level: str
    force_plan: bool = False
    # Some compound requests need a fallback contract on older model adapters.
    preflight: bool = False
    recall: bool = False
    archive: bool = False
    text_only: bool = False

    @property
    def plan(self):
        return self.force_plan or self.preflight


def effect_request(goal):
    """Ignore quoted payloads for data entry. Quoted button labels remain actionable."""
    text = unicodedata.normalize("NFKC", goal)
    def payload(match):
        prefix = text[max(0, match.start()-32):match.start()].rstrip(" :")
        if re.search(r"(?:搜索|查找|查询|输入|填写|键入|发送|回复|\b(?:search|type|fill|reply|send))$", prefix, re.I):
            return (match.group("verb") or "") + " … "
        return match.group()
    return _LITERAL.sub(payload, text)


def restrictions(goal):
    draft = bool(_DRAFT.search(_LITERAL.sub(r"\g<verb> … ", unicodedata.normalize("NFKC", goal))))
    return draft, draft or bool(_SENSITIVE.search(effect_request(goal)))


def classify(goal):
    text = _LITERAL.sub(r"\g<verb> … ", unicodedata.normalize("NFKC", goal)).strip()
    archive = bool(_ARCHIVE.search(text))
    memory = dict(archive=archive, recall=archive or bool(_HISTORY.search(text)))
    sequence = bool(_SEQUENCE.search(text))
    if _EXPLANATION.search(text) and not sequence and not _GUI.search(text):
        return Route("L1", text_only=not (_SCREEN.search(text) or memory["recall"]), **memory)

    # Let the user-only contract bind the URL and decide whether navigation
    # is requested. A literal URL by itself never enables a browser tool.
    if "://" in goal and re.search(r"独立浏览器|playwright|independent browser", text, re.I):
        return Route("L3", force_plan=True, **memory)

    # A result consumed by a later operation or an aggregation has a genuine
    # dependency. Navigation and editing steps alone do not create one.
    derived = bool(_DERIVE.search(text))
    output = bool(_OUTPUT.search(text))
    acquire = bool(_ACQUIRE.search(text))
    commit = bool(_SENSITIVE.search(text))
    capture = bool(re.search(r"截图|截屏|screenshot", text, re.I))
    if (_BATCH.search(text) or _MULTIPLE_EFFECTS.search(text)
            or (text.count("…") >= 2 and re.search(r"核验|核对|检查|比对|/checkxlsx\b", text, re.I))
            or (_SCOPE.search(text) and (derived or output or acquire or commit or capture))
            or (acquire and (output or capture or (commit and re.search(r"结果|内容|数据|价格|发给", text))))
            or (derived and (output or commit or acquire or sequence or "并" in text))
            or (capture and (output or commit))
            or re.search(r"对账|比价|对比|比较|汇总|调研|算(?:出|一下)?总|求和|"
                         r"如果.+(?:就|则)|根据.+(?:生成|选择|决定)|\b(?:compare|research|reconcile)\b", text, re.I)):
        return Route("L3", force_plan=True, **memory)

    if derived or output or re.search(r"多步|规划|调用技能|使用技能|MCP|workflow|识别屏幕|提取文字|OCR", text, re.I):
        return Route("L3", preflight=True, **memory)
    if sequence or (commit and "指定" in text):
        return Route("L2", preflight=True, **memory)
    if (commit or acquire or memory["recall"] or re.search(r"找到|聊天框|复制|粘贴|填写|回复", text)
            or len(_GUI.findall(text)) > 1):
        return Route("L2", **memory)
    return Route("L1", text_only=bool(re.fullmatch(r"你好[!。]?|hello[!.]?", text, re.I)), **memory)
