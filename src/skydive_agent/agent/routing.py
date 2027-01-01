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
    r"(?P<verb>(?:麻烦|请)?你?(?:帮我|给我)?(?:打开|下载|导出|提交|生成|删除|发送|保存|覆盖|比较|对比|比对|核对|核验|检查|读取|合并))?"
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
_GREETING = re.compile(
    r"(?:你好呀?|您好|嗨|哈[喽啰]|早安|早上好|上午好|中午好|下午好|晚上好|晚安|谢谢你?|"
    r"你是谁|你叫什么(?:名字)?|你能做什么|你会做什么|你在吗|"
    r"hello|hi|good (?:morning|afternoon|evening)|thanks|who are you)[\s!。.,~?]*", re.I)
_ARITHMETIC = re.compile(
    r"(?:(?:请|帮我)?(?:计算|算一下|算算)[: ]*)?(?=[\d(). ]*[\d])[\d ()+*/×÷.%-]*[+*/×÷-]"
    r"[\d ()+*/×÷.%-]+(?:\s*(?:=|等于|是)?\s*(?:几|多少)?)?[?。!]*")
_TEXT_TRANSFORM = re.compile(
    r"(?:翻译|译成|译为|翻成|翻为|润色|改写|概括|总结|校对|纠错|转成英文|转成中文|"
    r"\b(?:translate|summarize|rewrite|proofread)\b)", re.I)
_EXTERNAL = re.compile(
    r"网页|浏览器|文档|文件|文章|这段|上面|下面|刚才|网址|图片|菜单|鼠标|桌面|复制|粘贴|发[到给]|"
    r"保存|另存|导出|写入|查找|搜索|下载|上传|使用技能|调用|MCP|\b(?:file|browser|document|website)\b", re.I)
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
# Finding the right source and processing it are distinct outcomes even when
# spoken without “先…再…”. Exclude quoted material and simple search-box edits.
_FIND = re.compile(r"找(?:到|出|一下)?|搜(?:索|一下)?|查(?:找|询)?|收集|挑选|帮我选|\b(?:find|look up|locate|pick)\b", re.I)
_PROCESS = re.compile(r"翻译|译成|译为|翻成|整理|概括|提炼|摘录|提取|做成|生成|总结|汇总|比较|分析|"
                      r"\b(?:translate|summari[sz]e|extract|compare)\b", re.I)
_SOURCE = re.compile(r"文章|报道|视频|教程|论文|文献|资料|攻略|新闻|帖子|链接|(?:篇|个|份).{0,16}的"
                     r"|(?:article|paper|video|tutorial|report)s?\b", re.I)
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


def standalone_draft_constraint(text):
    return bool(_DRAFT.fullmatch(unicodedata.normalize('NFKC', text).strip(' \t\r\n,.!?。！？')))


def restrictions(goal):
    draft = bool(_DRAFT.search(_LITERAL.sub(r"\g<verb> … ", unicodedata.normalize("NFKC", goal))))
    return draft, draft or bool(_SENSITIVE.search(effect_request(goal)))


def _self_contained(goal, text):
    """Only explicit self-contained prompts can opt out of desktop access."""
    if _SCREEN.search(text) or _GUI.search(text) or _EXTERNAL.search(text):
        return False
    if _GREETING.fullmatch(text) or _ARITHMETIC.fullmatch(text):
        return True
    if _EXPLANATION.search(text):
        return not re.search(r"[,，;；。\n]|并(?:发|提|删|清)|\band\b", text, re.I)
    if not _TEXT_TRANSFORM.search(text) or _SENSITIVE.search(text) or _OUTPUT.search(text):
        return False
    # Quoted text may itself contain instructions. Files and URLs also turn
    # into ellipses during classification, but require a distinct data source.
    if re.search(r'https?://|[\w-]+\.(?:xlsx?|docx?|pptx?|csv|pdf|txt|md|png|jpe?g)\b', goal, re.I):
        return False
    return bool(re.search(r'“[^”]+”|「[^」]+」|『[^』]+』|‘[^’]+’|"[^"]+"|\'[^\']+\'', goal)
                or re.search(r"(?:翻译|译为|润色|改写|总结|概括)(?:一下)?"
                             r"(?:(?:成|为)(?:中文|英文|英语|汉语|日语|法语|德语))?\s*:\s*\S", text)
                or re.fullmatch(r"(?:请|帮我)?(?:把|将)?\s*[A-Za-z][A-Za-z ',.!?]*"
                                r"\s*(?:翻译成|翻成|译成|翻译为|译为)中文[。! ]*", text))


_VOICE_STATUS = re.compile(
    r"(?:那|所以)?(?:你|刚才|上一个任务|任务|现在|到底|已经|都|真的|两个|这两个)*"
    r"(?:打开|执行|处理|做|完成|弄|发送|发出|运行|找到|查到|开始|成功|搞定|结束|保存)"
    r"(?:好了|好|了|完了|成功了|完|过)?(?:吗|么|没|没有|了吗|了没|了没有|嘛)|"
    r"(?:现在|当前|任务|刚才的任务)?(?:进度如何|进度怎么样了?|到哪一步了|怎么样了|什么进度)")


def voice_intent(goal, *, match_skill=None):
    """Local routing only. Never infer an action from model output or screen text."""
    text = unicodedata.normalize("NFKC", goal).strip(" ，,。.!！?？~")
    if _VOICE_STATUS.fullmatch(re.sub(r"[,，\s]", "", text)):
        return "status"
    text = _LITERAL.sub(r"\g<verb> … ", text)
    if goal.rstrip().endswith(("?", "？")) or re.search(
                 r"不要|不必|不用|先别|别再|禁止|暂时不|取消|算了|不许|不准|无需|别打开|"
                 r"别(?:点|按|输|发|删|保存|操作)|不想|不能|是什么意思|什么意思|会怎样|会发生|[?？]|"
                 r"怎么|如何|能不能|能否|为什么|是不是|可不可以|教我|假如|如果|假设|"
                 r"没打开|打不开|已经打开|(?:吗|么|嘛|呢)$|\b(?:don't|never|not|how|why|if)\b", text, re.I):
        return "conversation"
    if re.search(r"^(?:嗯|好[的吧]?|那|现在|请|麻烦|你|帮我|给我|先|再|去|一下|直接|赶紧|"
                 r"重新|可以|能|把|将|[ ,，])*(?:打开|启动|切换到|滚动|翻页|搜索|搜一下|查找|"
                 r"查一下|找一下|找一篇|找出|查阅|对比|比较|汇总|统计|截图|截屏|标注|圈出|框出|"
                 r"整理|新建|创建|运行浏览器|(?:向|往)[上下](?:翻|滑|滚)|"
                 r"点(?:击|开|一下|选)|双击|右键|单击|选中|勾选|切换|填写|输入|键入|粘贴|复制|"
                 r"另存为|保存|导出|调出|下载|按下|按回车|读取|调用技能|启动手势|开启手势|"
                 r"安装(?:一下)?\s*(?:Excel\s*)?MCP|"
                 r"(?:open|launch|search|scroll|find|compare|click|type|paste|save)\b)", text, re.I):
        return "action"
    if (re.search(r"^(?:请|你|帮我|麻烦|把|将|在|桌面|电脑|浏览器|文件夹|这|我有|我的|我桌面)", text)
            and re.search(r"(?:把|将).{1,80}(?:打开|调出|切换到|圈出|框出|整理|汇总|另存为|保存|导出|粘贴|复制到)|"
                          r"(?:桌面|网页|浏览器|电脑|文件夹|搜索框|输入框|窗口|页面|屏幕|微信|表格).{0,60}"
                          r"(?:打开|搜索|查找|筛选|整理|翻译|输入|粘贴|填写|点击|点开|选中|保存|导出)", text)
            and not re.search(r"讲解|解释|描述|意思|说过|原文|朗读|读出|复述|提示词|[?？]", goal)):
        return "action"
    # An enabled skill can have its own command prefix. Keep the checks for
    # questions, quotes and negative instructions ahead of prefix matching.
    if match_skill and not re.search(r"讲解|解释|描述|意思|说过|原文|朗读|复述|提示词", text):
        if match_skill(goal):
            return "action"
    return "conversation"


def needs_desktop_effect(goal):
    """A read, overlay or mouse move cannot satisfy a request to act on the desktop."""
    return bool(re.search(
        r"打开|启动|切换到|调出|点击|点开|点一下|双击|单击|右键|填写|输入|粘贴|另存为|保存|导出|"
        r"按下|按回车|提交|发送|下载|\b(?:open|launch|click|type|paste|save)\b",
        _LITERAL.sub(r"\g<verb> … ", goal), re.I))


def multiple_documents(goal):
    return bool(re.search(r"(?:打开|调出)", goal) and re.search(
        r"(?:[两二三四五六七八九十2-9]|[1-9]\d+)\s*[个份张本]?\s*(?:word|excel|表格|文件|文档|工作簿|pdf)", goal, re.I))


def classify(goal):
    text = _LITERAL.sub(r"\g<verb> … ", unicodedata.normalize("NFKC", goal)).strip()
    archive = bool(_ARCHIVE.search(text))
    memory = dict(archive=archive, recall=archive or bool(_HISTORY.search(text)))
    sequence = bool(_SEQUENCE.search(text))
    if not sequence and not memory["recall"] and _self_contained(goal, text):
        return Route("L1", text_only=True, **memory)
    if _EXPLANATION.search(text) and not sequence and not _GUI.search(text):
        return Route("L1", **memory)

    # Let the user-only contract bind the URL and decide whether navigation
    # is requested. A literal URL by itself never enables a browser tool.
    if "://" in goal and re.search(r"独立浏览器|playwright|independent browser", text, re.I):
        return Route("L3", force_plan=True, **memory)

    # A result consumed by a later operation or an aggregation has a genuine
    # dependency. Navigation and editing steps alone do not create one.
    derived = bool(_DERIVE.search(text))
    output = bool(_OUTPUT.search(text))
    acquire = bool(_ACQUIRE.search(text))
    find = _FIND.search(text)
    if find and not re.search(r"^(?:请|帮我)?(?:输入|键入|打字|填写|粘贴)", text):
        source = _SOURCE.search(text)
        if ((source or re.search(r"网站|网上|网页|浏览器|文件|价格|表格|报价", text))
                and _PROCESS.search(text)):
            return Route("L3", force_plan=True, **memory)
        if source:
            # Selecting a result requires opening and checking it, even for one item.
            return Route("L2", preflight=True, **memory)
    commit = bool(_SENSITIVE.search(text))
    capture = bool(re.search(r"截图|截屏|screenshot", text, re.I))
    if (_BATCH.search(text) or _MULTIPLE_EFFECTS.search(text) or multiple_documents(text)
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
    return Route("L1", **memory)
