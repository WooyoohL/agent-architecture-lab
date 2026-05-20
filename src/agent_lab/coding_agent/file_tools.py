from __future__ import annotations

from agent_lab.coding_agent.workspace import Workspace
from agent_lab.core.tools import Tool, ToolRegistry


def create_file_tools(workspace: Workspace) -> list[Tool]:
    return [
        Tool(
            name="list_files",
            description="List files under a workspace path.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
            },
            fn=lambda args: workspace.list_files(args.get("path", ".")),
        ),
        Tool(
            name="read_file",
            description="Read a UTF-8 text file inside the workspace.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            fn=lambda args: workspace.read_file(args["path"]),
        ),
        Tool(
            name="write_file",
            description="Write a UTF-8 text file inside the workspace.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            fn=lambda args: workspace.write_file(args["path"], args["content"]),
        ),
        Tool(
            name="search_code",
            description="Search workspace text files with simple substring matching.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            fn=lambda args: [
                match.to_dict() for match in workspace.search_code(args["query"])
            ],
        ),
    ]


def register_file_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    for tool in create_file_tools(workspace):
        registry.register(tool)
