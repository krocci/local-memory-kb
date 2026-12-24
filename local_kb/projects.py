"""Trusted local project directory registry with automatic Git/folder discovery and .knowledge/ view renderer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .models import now_local_iso


@dataclass(frozen=True)
class ProjectEntry:
    project_id: str
    name: str
    scope: str
    visibility: str = "project"
    entity_id: str | None = None
    roots: tuple[str, ...] = ()
    historical_roots: tuple[str, ...] = ()
    exclude_paths: tuple[str, ...] = ()
    related_entities: tuple[str, ...] = ()


def normalize_path(path_str: str) -> str:
    """Normalize Windows/POSIX paths including \\?\\ extended prefixes for deterministic matching."""
    s = path_str.strip()
    if s.startswith("\\\\?\\"):
        s = s[4:]
    s = s.replace("\\", "/")
    s = re.sub(r"/+", "/", s).rstrip("/")
    if re.match(r"^[A-Za-z]:/", s) or re.match(r"^[A-Za-z]:$", s):
        s = s.lower()
    return s


def _slugify_project_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff._-]+", "-", name.strip()).strip("-._")
    cleaned = cleaned.lower()
    return cleaned[:64] if cleaned else "personal-general"


def _find_git_root(path: Path) -> Path | None:
    try:
        cur = path.resolve()
    except OSError:
        return None
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _is_generic_home_dir(path: Path) -> bool:
    try:
        resolved = path.resolve()
        home = Path.home().resolve()
    except OSError:
        return False
    if resolved == home or resolved == resolved.anchor or str(resolved) == resolved.anchor:
        return True
    generic_names = {"desktop", "documents", "downloads", "users", "tmp", "temp"}
    if resolved.parent == home and resolved.name.lower() in generic_names:
        return True
    return False


def _parse_simple_projects_yaml(text: str) -> list[ProjectEntry]:
    """Zero-dependency parser for the config/projects.yaml format."""
    projects: list[dict] = []
    current: dict | None = None
    current_list_key: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and stripped in ("projects:", "version: 1"):
            continue
        if stripped.startswith("- project_id:"):
            if current is not None:
                projects.append(current)
            val = stripped.split(":", 1)[1].strip().strip("\"'")
            current = {"project_id": val}
            current_list_key = None
            continue
        if current is None:
            continue
        if stripped.startswith("- ") and current_list_key:
            current.setdefault(current_list_key, []).append(stripped[2:].strip().strip("\"'"))
            continue
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            if v == "" or v == "[]":
                current[k] = []
                current_list_key = k if v == "" else None
            else:
                current[k] = v.strip("\"'")
                current_list_key = None

    if current is not None:
        projects.append(current)

    return [
        ProjectEntry(
            project_id=p["project_id"],
            name=p.get("name", p["project_id"]),
            scope=p.get("scope", "dev"),
            visibility=p.get("visibility", "project"),
            entity_id=p.get("entity_id"),
            roots=tuple(p.get("roots", ())),
            historical_roots=tuple(p.get("historical_roots", ())),
            exclude_paths=tuple(p.get("exclude_paths", ())),
            related_entities=tuple(p.get("related_entities", ())),
        )
        for p in projects
    ]


class ProjectRegistry:
    def __init__(self, entries: list[ProjectEntry] | None = None, *, auto_discover: bool = True):
        self._entries: dict[str, ProjectEntry] = {}
        self.auto_discover = auto_discover
        for e in entries or []:
            self._entries[e.project_id] = e

    @classmethod
    def from_yaml(cls, path: str | Path, *, auto_discover: bool = True) -> "ProjectRegistry":
        p = Path(path).expanduser()
        if not p.exists():
            return cls([], auto_discover=auto_discover)
        return cls(_parse_simple_projects_yaml(p.read_text(encoding="utf-8")), auto_discover=auto_discover)

    def list_projects(self) -> list[ProjectEntry]:
        return list(self._entries.values())

    def get(self, project_id: str) -> ProjectEntry | None:
        return self._entries.get(project_id)

    def resolve_cwd(self, cwd: str | Path) -> tuple[ProjectEntry | None, str]:
        """Resolve a working directory to the most-specific registered project.
        Falls back to automatic Git-root / folder discovery when auto_discover=True.
        Returns (ProjectEntry | None, match_kind: 'active_root' | 'historical_root' | 'auto_git' | 'auto_dir' | 'none').
        """
        raw = str(cwd or "").strip()
        if not raw:
            return None, "none"

        norm_cwd = normalize_path(raw)
        best: tuple[int, str, ProjectEntry] | None = None
        for entry in self._entries.values():
            for kind, roots in (("active_root", entry.roots), ("historical_root", entry.historical_roots)):
                for root in roots:
                    nr = normalize_path(root)
                    if not nr:
                        continue
                    if norm_cwd == nr or norm_cwd.startswith(nr + "/"):
                        score = len(nr) + (10000 if kind == "active_root" else 0)
                        if best is None or score > best[0]:
                            best = (score, kind, entry)
        if best is not None:
            return best[2], best[1]

        if not self.auto_discover:
            return None, "none"

        cleaned_raw = raw[4:] if raw.startswith("\\\\?\\") else raw
        path_obj = Path(cleaned_raw)
        if path_obj.exists():
            git_root = _find_git_root(path_obj)
            if git_root is not None and not _is_generic_home_dir(git_root):
                pid = _slugify_project_id(git_root.name)
                return (
                    ProjectEntry(
                        project_id=pid,
                        name=git_root.name,
                        scope="dev",
                        visibility="project",
                        entity_id=pid,
                        roots=(str(git_root),),
                    ),
                    "auto_git",
                )
            if _is_generic_home_dir(path_obj):
                return None, "none"

        # Non-existent or non-git path: derive from leaf directory name unless it's a root/drive
        leaf = norm_cwd.rsplit("/", 1)[-1]
        if not leaf or leaf.endswith(":") or leaf.lower() in ("home", "users", "desktop", "documents", "downloads", "tmp", "temp"):
            return None, "none"
        pid = _slugify_project_id(leaf)
        return (
            ProjectEntry(
                project_id=pid,
                name=leaf,
                scope="dev",
                visibility="project",
                entity_id=pid,
                roots=(raw,),
            ),
            "auto_dir",
        )


def render_knowledge_view(
    out_dir: str | Path,
    project: ProjectEntry,
    claims: list[dict],
    relations: list[dict],
) -> list[Path]:
    """Render read-only .knowledge/ navigation views with collector-exclusion header."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    generated_at = now_local_iso()
    banner = (
        f"<!-- pkb-generated-view: true; project={project.project_id}; generated_at={generated_at} -->\n"
        f"> 自动生成只读视图（生成时间：{generated_at}），采集器自动排除本目录；请通过 `local-kb` / MCP 修改权威条目。\n\n"
    )

    readme = target / "README.md"
    readme.write_text(
        banner
        + f"# {project.name} (`{project.project_id}`)\n\n"
        + f"- **作用域**：`{project.scope}` · **默认可见性**：`{project.visibility}`\n"
        + f"- **关联核心实体**：{', '.join(f'`{e}`' for e in project.related_entities) or '无'}\n"
        + f"- **活跃知识条目**：{len(claims)} 条 · **活跃关系边**：{len(relations)} 条\n\n"
        + "## 视图文件\n\n- [overview.md](overview.md) — 现行状态与核心事实\n- [relations.md](relations.md) — 跨项目与依赖关系\n",
        encoding="utf-8",
    )

    overview = target / "overview.md"
    lines = [banner, f"# {project.name} — 现行概况\n\n"]
    if not claims:
        lines.append("暂无活跃条目。\n")
    else:
        for c in claims:
            lines.append(
                f"- **`{c['claim_key']}`** (r{c['revision']}, {c['tier']}, {c.get('observed_on') or '日期待核'}): "
                f"{c['body']} _(来源: `{c['source_ref']}`)_\n"
            )
    overview.write_text("".join(lines), encoding="utf-8")

    rel_file = target / "relations.md"
    rlines = [banner, f"# {project.name} — 关联关系\n\n"]
    if not relations:
        rlines.append("暂无活跃关系。\n")
    else:
        rlines.append("| 源实体 | 关系 | 目标实体 | 环境 | 依据 |\n|---|---|---|---|---|\n")
        for r in relations:
            rlines.append(
                f"| `{r['src_entity_id']}` | `{r['rel_type']}` | `{r['dst_entity_id']}` | `{r['env']}` | {r.get('evidence_note','')} |\n"
            )
    rel_file.write_text("".join(rlines), encoding="utf-8")
    return [readme, overview, rel_file]
