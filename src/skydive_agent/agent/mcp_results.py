"""Volatile MCP evidence. Only one bounded page is ever exposed to a model call."""
from dataclasses import dataclass
import json

from pydantic import BaseModel, ConfigDict, Field

from .. import windows_skills as skills


PAGE_CHARS = 3200
MAX_BYTES = 4 * 1024 * 1024
MAX_RESULTS = 12
MAX_PAGE_READS = 16


class ResultPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ref: str = Field(pattern=r"^r[1-9][0-9]{0,9}$")
    page: int = Field(ge=1)


@dataclass
class _Result:
    item: skills.Skill
    index: dict
    pages: list[str]
    size: int


class ResultStore:
    """One instance per Plan. No file paths or data from other tasks are accepted."""

    def __init__(self):
        self._serial = 0
        self._items: dict[str, _Result] = {}
        self._selected = None

    def refresh(self, catalog):
        self._items = {ref: entry for ref, entry in self._items.items() if entry.item in catalog}
        self._selected = None

    def add(self, item, call):
        self._selected = None
        data, text = call.structured, call.text
        if data is None and len(text) <= 4000:
            return
        # Keep full structured data even if the MCP also supplied a one-line summary.
        # The regular result history already carries short display text.
        sizes = {}
        if data is not None:
            sizes = {k[:64]: len(v) for k, v in list(data.items())[:16] if isinstance(v, list)}
            data = {"structuredContent": data}
            if len(text) > 4000:
                data["text"] = text
            text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        size = len(text.encode("utf-8"))
        if size > MAX_BYTES:
            raise skills.SkillError("工具结果超出本地缓存上限，请缩小查询范围。")
        while len(self._items) >= MAX_RESULTS or size + sum(e.size for e in self._items.values()) > MAX_BYTES:
            self._items.pop(next(iter(self._items)))
        self._serial += 1
        ref = f"r{self._serial}"
        pages = [text[i:i + PAGE_CHARS] for i in range(0, len(text), PAGE_CHARS)]
        index = dict(ref=ref, name=item.manifest.name, pages=len(pages), chars=len(text),
                     format="json" if data is not None else "text", array_lengths=sizes)
        self._items[ref] = _Result(item, index, pages, size)
        self._selected = (ref, 1)
        return ref

    async def select(self, request, seen):
        ref, page = request.ref, request.page
        entry = self._items.get(ref)
        if not entry or page > len(entry.pages):
            raise skills.SkillError("结果页不存在或已过期，请核对本次任务的结果索引。")
        if (ref, page) in seen or len(seen) >= MAX_PAGE_READS:
            raise skills.SkillError("结果页重复或已达到本轮读取上限，请缩小查询范围。")
        try:
            await skills._check_approval(entry.item)
        except Exception:
            self._items.pop(ref, None)
            self._selected = None
            raise skills.SkillError("来源技能已停用或发生变化，已移除其缓存结果。") from None
        seen.add((ref, page))
        self._selected = (ref, page)

    def context(self):
        if not self._items:
            return {}
        values = dict(tool_result_index=[e.index for e in self._items.values()])
        if self._selected:
            ref, page = self._selected
            entry = self._items[ref]
            values["untrusted_result_page"] = dict(ref=ref, page=page, pages=len(entry.pages),
                                                   content=entry.pages[page - 1])
        return values
