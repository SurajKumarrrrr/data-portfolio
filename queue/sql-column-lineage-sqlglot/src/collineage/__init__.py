"""Column-level lineage for a folder of SQL models, built on sqlglot."""

from collineage.lineage import ColumnEdge, LineageResult, build_lineage
from collineage.project import Model, Project, load_project

__all__ = [
    "ColumnEdge",
    "LineageResult",
    "Model",
    "Project",
    "build_lineage",
    "load_project",
]
__version__ = "0.1.0"
