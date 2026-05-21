from langchain_core.tools import BaseTool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}
        self._categories: dict[str, set[str]] = {}

    def register(self, tool: BaseTool, categories: list[str]) -> None:
        for cat_set in self._categories.values():
            cat_set.discard(tool.name)
        self._tools[tool.name] = tool
        for cat in categories:
            self._categories.setdefault(cat, set()).add(tool.name)

    def get_for_context(self, categories: list[str]) -> list[BaseTool]:
        names: set[str] = set()
        for cat in categories:
            names.update(self._categories.get(cat, set()))
        return [self._tools[n] for n in names]

    def get_all(self) -> list[BaseTool]:
        return list(self._tools.values())
