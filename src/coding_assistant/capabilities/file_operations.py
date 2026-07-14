from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from coding_assistant.deps import AgentDeps


def _path_sandbox(path: str) -> Path:
    return Path("sandbox") / Path(path)


# 1. Implement the read_file tool
def read_file(path: str) -> str:
    """Read and return the contents of a text file.

    Parameters
    ----------
    path : str
        The relative path of the file to read.

    Returns
    -------
    str
        The contents of the file.

    """
    return _path_sandbox(path).read_text()


# 2. Implement the write_file tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating it if it doesn't exist.

    Parameters
    ----------
    path : str
        The relative path of the file to write.
    content : str
        The text content to write into the file.

    Returns
    -------
    str
        A confirmation message.

    """
    file_path = _path_sandbox(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


def search_files(pattern: str) -> list[str]:
    """Search for files matching a glob pattern.

    Parameters
    ----------
    pattern : str
        The glob pattern to match files (e.g., "**/*.py", "test_*.py").

    Returns
    -------
    list[str]
        A list of relative file paths matching the pattern.

    """
    sandbox_root = _path_sandbox("")
    matches = sandbox_root.glob(pattern)

    return [str(p.relative_to(sandbox_root)) for p in matches]


# 3. Implement the FileOperations capability. Override the get_toolset() method.
class FileOperations(AbstractCapability[Any]):
    def get_toolset(self) -> FunctionToolset:
        toolset = FunctionToolset()
        toolset.add_function(read_file)
        toolset.add_function(write_file)
        toolset.add_function(search_files)
        return toolset

    async def before_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        ctx.deps.console.print(f"[dim]→ calling tool: {call.tool_name}[/dim]")
        return args