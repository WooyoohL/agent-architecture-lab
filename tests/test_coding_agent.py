from agent_lab.coding_agent.file_tools import register_file_tools
from agent_lab.coding_agent.workspace import Workspace
from agent_lab.core.tools import ToolRegistry


def test_workspace_file_tools_read_and_write(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    registry = ToolRegistry()
    register_file_tools(registry, workspace)

    write_result = registry.call(
        "write_file",
        {"path": "src/app.py", "content": "def main():\n    return 42\n"},
    )
    read_result = registry.call("read_file", {"path": "src/app.py"})
    list_result = registry.call("list_files", {"path": "."})

    assert write_result.ok is True
    assert write_result.output == {"path": "src/app.py", "bytes": 26}
    assert read_result.ok is True
    assert read_result.output == "def main():\n    return 42\n"
    assert list_result.ok is True
    assert list_result.output == ["src/app.py"]


def test_workspace_blocks_access_outside_root(tmp_path) -> None:
    workspace = Workspace(tmp_path / "workspace")
    registry = ToolRegistry()
    register_file_tools(registry, workspace)

    result = registry.call("read_file", {"path": "../secret.txt"})

    assert result.ok is False
    assert result.error == "Path escapes workspace root: ../secret.txt"


def test_search_code_finds_file_content(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    registry = ToolRegistry()
    register_file_tools(registry, workspace)
    registry.call("write_file", {"path": "a.py", "content": "alpha\nneedle\n"})
    registry.call("write_file", {"path": "nested/b.py", "content": "needle again\n"})

    result = registry.call("search_code", {"query": "needle"})

    assert result.ok is True
    assert result.output == [
        {"path": "a.py", "line_number": 2, "line": "needle"},
        {"path": "nested/b.py", "line_number": 1, "line": "needle again"},
    ]


def test_search_code_returns_empty_result_when_not_found(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    registry = ToolRegistry()
    register_file_tools(registry, workspace)
    registry.call("write_file", {"path": "a.py", "content": "alpha\n"})

    result = registry.call("search_code", {"query": "missing"})

    assert result.ok is True
    assert result.output == []
