from pathlib import Path
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_lab.coding_agent.file_tools import register_file_tools
from agent_lab.coding_agent.workspace import Workspace
from agent_lab.core.tools import ToolRegistry


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        workspace = Workspace(temp_dir)
        registry = ToolRegistry()
        register_file_tools(registry, workspace)

        print("[TOOL_CALL] write_file src/app.py")
        print(
            registry.call(
                "write_file",
                {"path": "src/app.py", "content": "def main():\n    return 42\n"},
            )
        )

        print("[TOOL_CALL] list_files .")
        print(registry.call("list_files", {"path": "."}))

        print("[TOOL_CALL] read_file src/app.py")
        print(registry.call("read_file", {"path": "src/app.py"}))

        print('[TOOL_CALL] search_code {"query": "return"}')
        print(registry.call("search_code", {"query": "return"}))

        print("[TOOL_CALL] read_file ../secret.txt")
        print(registry.call("read_file", {"path": "../secret.txt"}))


if __name__ == "__main__":
    main()
