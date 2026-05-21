import pytest
from langchain_core.tools import tool
from pip_code.tools.registry import ToolRegistry


@tool
def tool_a(x: str) -> str:
    """Tool A."""
    return f"A: {x}"


@tool
def tool_b(y: int) -> str:
    """Tool B."""
    return f"B: {y}"


@tool
def tool_c(z: str) -> str:
    """Tool C."""
    return f"C: {z}"


class TestToolRegistry:
    def test_register_and_get_all(self):
        registry = ToolRegistry()
        registry.register(tool_a, ["core"])
        registry.register(tool_b, ["core"])
        assert len(registry.get_all()) == 2

    def test_get_by_category(self):
        registry = ToolRegistry()
        registry.register(tool_a, ["file"])
        registry.register(tool_b, ["shell"])
        registry.register(tool_c, ["file", "shell"])
        assert len(registry.get_for_context(["file"])) == 2
        assert len(registry.get_for_context(["shell"])) == 2
        assert tool_c in registry.get_for_context(["file"])

    def test_duplicate_registration_overwrites_categories(self):
        registry = ToolRegistry()
        registry.register(tool_a, ["core"])
        registry.register(tool_a, ["extended"])
        assert len(registry.get_for_context(["extended"])) == 1
        assert len(registry.get_for_context(["core"])) == 0
