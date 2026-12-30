"""A bounded, topologically ordered plan. Scheduling state never grants permissions."""
from dataclasses import dataclass
import re


LAYOUT_PROMPT = (
    ' For multiple milestones include "dependencies" and "inputs" as arrays, one row per '
    'step. dependencies lists earlier step numbers required for that result (1-based), '
    'e.g. [[],[],[1,2],[3]]. inputs lists the 1-based acceptance item numbers used '
    'by each step. Separate independent requirements so changes can be localized. '
    'Preserve exact labels and inputs of unchanged results. If unsure, omit both.'
)


@dataclass
class Node:
    id: int
    title: str
    parents: list[int]
    inputs: list[str]
    done: bool = False
    observation: str = ""


def _layout(rows, count, bounds, *, require_items=False):
    return (isinstance(rows, list) and len(rows) == count
            and all(isinstance(row, list) and (row or not require_items)
                    and all(type(n) is int and 1 <= n <= bounds(i) for n in row)
                    and len(row) == len(set(row)) for i, row in enumerate(rows)))


class Milestones:
    def __init__(self):
        self.nodes: list[Node] = []
        self.serial = 0
        self.version = 0
        self.mapped = False
        self.retained = set()
        self.recheck = set()

    def replace(self, steps, requirements, dependencies=None, inputs=None, completed=0):
        """Older models can supply just steps. A cycle or forward edge falls back to serial."""
        size = len(steps)
        mapped = (_layout(dependencies, size, lambda index: index)
                  and _layout(inputs, size, lambda _: len(requirements), require_items=True))
        # A new progress estimate supersedes the old one. Only independently
        # reviewed observations can keep nodes complete beyond that prefix.
        # Don't discard a validated diagram if a later progress-only reply omits it.
        if (self.mapped and dependencies is None and inputs is None
                and steps == [n.title for n in self.nodes]
                and all(req in requirements for n in self.nodes for req in n.inputs)):
            for i, node in enumerate(self.nodes):
                node.done = i < completed or bool(node.observation)
            return
        labels = [n.title for n in self.nodes]
        old = {n.title: n for n in self.nodes if steps.count(n.title) == labels.count(n.title) == 1}
        nodes = []
        reusable = set()
        for i, title in enumerate(steps):
            prior = old.get(title)
            if not prior:
                self.serial += 1
            parents = dependencies[i] if mapped else ([i] if i else [])
            node = Node(prior.id if prior else self.serial, title,
                        sorted(nodes[j - 1].id for j in parents),
                        sorted(requirements[k - 1] for k in inputs[i]) if mapped else [])
            if (prior and mapped and self.mapped and prior.parents == node.parents
                    and prior.inputs == node.inputs and all(k in reusable for k in node.parents)):
                reusable.add(node.id)
                node.observation = prior.observation
            node.done = i < completed or bool(node.observation)
            nodes.append(node)
        self.nodes, self.mapped = nodes, mapped
        self.retained.intersection_update(reusable)
        self.recheck.intersection_update(n.id for n in nodes)

    def revise(self, previous, current):
        """Keep only unaffected ancestors. Changed inputs invalidate all downstream results."""
        self.version += 1
        valid = set()
        completed = {node.id for node in self.nodes if node.done}
        requirements = (current or {}).get("acceptance", [])
        # An unchanged interpretation cannot explain a correction. Fall back to rechecking.
        localized = (self.mapped and previous and current
                     and current.get("revision", "proceed") == "proceed"
                     and requirements != previous.get("acceptance")
                     and current.get("visible") == previous.get("visible")
                     and current.get("desktop_capture") == previous.get("desktop_capture"))
        for node in self.nodes:
            if (localized and node.observation and all(r in requirements for r in node.inputs)
                    and all(k in valid for k in node.parents) and self._reusable(node)):
                valid.add(node.id)
            else:
                node.done, node.observation = False, ""
        self.retained = valid
        self.recheck = completed - valid

    @property
    def prefix(self):
        return next((i for i, n in enumerate(self.nodes) if not n.done), len(self.nodes))

    def _reusable(self, node):
        # Always verify terminal deliverables, actions with external effects and mutable files.
        return (any(node.id in n.parents for n in self.nodes)
                and not re.search(r"发送|发给|提交|上传|付款|下单|删除|覆盖|保存|导出|写入|截图|截屏|"
                                  r"send|submit|upload|pay|delete|save|export|write|capture",
                                  " ".join([node.title, *node.inputs]), re.I))

    def record(self, observations):
        if len(observations) != len(self.nodes):
            return
        confirmed = set()
        for node, text in zip(self.nodes, observations):
            node.done = bool(text.strip()) and all(k in confirmed for k in node.parents)
            node.observation = text.strip()[:200] if node.done else ""
            if node.done:
                confirmed.add(node.id)

    def reviewed(self):
        valid = set()
        for node in self.nodes:
            if (self.mapped and node.observation and self._reusable(node)
                    and valid.issuperset(node.parents)):
                valid.add(node.id)
        return [node.observation if node.id in valid else "" for node in self.nodes]

    def state(self, *, public=False):
        done = {n.id for n in self.nodes if n.done}
        data = dict(revision=self.version, ids=[n.id for n in self.nodes],
                    parents=[n.parents for n in self.nodes], done=sorted(done),
                    ready=[n.id for n in self.nodes if not n.done and done.issuperset(n.parents)])
        if self.retained or self.recheck:
            data.update(retained=sorted(self.retained & done), recheck=sorted(self.recheck - done))
        if not public:
            data["reviewed"] = [dict(id=n.id, evidence=n.observation) for n in self.nodes if n.observation]
        return data

    def snapshot(self):
        # Checkpoint the structure only. Plan already retains redacted facts and receipts.
        return dict(version=self.version, serial=self.serial, mapped=self.mapped,
                    nodes=[dict(id=n.id, title=n.title, parents=n.parents, inputs=n.inputs) for n in self.nodes])

    def restore(self, steps, snapshot):
        """Restore edges for scheduling. Evidence must be checked again after a restart."""
        if not isinstance(snapshot, dict):
            return
        try:
            nodes = []
            seen = set()
            for row in snapshot["nodes"]:
                key, parents = row["id"], row["parents"]
                if (type(key) is not int or key <= 0 or key in seen or not isinstance(parents, list)
                        or any(type(k) is not int or k not in seen for k in parents)
                        or not isinstance(row["inputs"], list)
                        or any(not isinstance(s, str) for s in row["inputs"])):
                    return
                seen.add(key)
                nodes.append(Node(key, row["title"], parents, row["inputs"]))
            if [n.title for n in nodes] != steps:
                return
            self.serial = max(int(snapshot["serial"]), max(seen, default=0))
            self.version = int(snapshot["version"])
            self.nodes, self.mapped = nodes, snapshot["mapped"] is True
        except (KeyError, ValueError, TypeError):
            return
