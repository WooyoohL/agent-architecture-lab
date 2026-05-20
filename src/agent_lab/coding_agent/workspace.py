from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SearchMatch:
    path: str
    line_number: int
    line: str

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "line_number": self.line_number,
            "line": self.line,
        }


class Workspace:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, path: str | Path) -> Path:
        candidate = (self.root / path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError(f"Path escapes workspace root: {path}")
        return candidate

    def list_files(self, path: str = ".") -> list[str]:
        target = self.resolve(path)
        if not target.exists():
            return []
        if target.is_file():
            return [self._relative_path(target)]
        return [
            self._relative_path(item)
            for item in sorted(target.rglob("*"))
            if item.is_file()
        ]

    def read_file(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return target.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> dict[str, object]:
        target = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": self._relative_path(target), "bytes": len(content.encode("utf-8"))}

    def search_code(self, query: str) -> list[SearchMatch]:
        if not query:
            return []

        matches: list[SearchMatch] = []
        for file_path in sorted(self.root.rglob("*")):
            if not file_path.is_file():
                continue

            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue

            for index, line in enumerate(lines, start=1):
                if query in line:
                    matches.append(
                        SearchMatch(
                            path=self._relative_path(file_path),
                            line_number=index,
                            line=line,
                        )
                    )
        return matches

    def _relative_path(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()
