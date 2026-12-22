"""Write the same orders table as Parquet in different physical layouts."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from perflab.datagen import Dataset


@dataclass(frozen=True)
class Layout:
    """A physical Parquet layout: sort order, hive partitioning, row group size, codec."""

    name: str
    description: str
    order_by: str | None = None
    partition_by: tuple[str, ...] = field(default_factory=tuple)
    row_group_size: int = 122_880
    compression: str = "zstd"

    def directory(self, root: Path) -> Path:
        return Path(root) / "layouts" / self.name

    def scan_expr(self, root: Path) -> str:
        """SQL table expression that reads this layout."""
        d = self.directory(root).as_posix()
        if self.partition_by:
            return f"read_parquet('{d}/**/*.parquet', hive_partitioning = true)"
        return f"read_parquet('{d}/orders.parquet')"


# Layouts used by the pruning experiment. All contain exactly the same rows.
PRUNING_LAYOUTS = [
    Layout("flat_unsorted", "1 file, arrival order (random dates)"),
    Layout("flat_sorted_date", "1 file, sorted by order_date", order_by="order_date, order_id"),
    Layout(
        "hive_year_month",
        "hive-partitioned by year/month, sorted inside",
        order_by="order_date, order_id",
        partition_by=("year", "month"),
    ),
    Layout(
        "flat_sorted_customer",
        "1 file, sorted by customer_id",
        order_by="customer_id, order_date",
    ),
]


def row_group_layout(row_group_size: int) -> Layout:
    return Layout(
        f"sorted_rg_{row_group_size}",
        f"sorted by date, row groups of {row_group_size:,} rows",
        order_by="order_date, order_id",
        row_group_size=row_group_size,
    )


def codec_layout(codec: str) -> Layout:
    return Layout(
        f"sorted_{codec}",
        f"sorted by date, {codec} compression",
        order_by="order_date, order_id",
        compression=codec,
    )


def register(con: duckdb.DuckDBPyConnection, data: Dataset) -> None:
    """Expose the Arrow tables to DuckDB as views (zero-copy)."""
    con.register("src_orders", data.orders)
    con.register("src_customers", data.customers)
    con.register("src_products", data.products)


def write_layout(con: duckdb.DuckDBPyConnection, layout: Layout, root: Path) -> Path:
    """Write ``src_orders`` in the given layout. Overwrites any previous output."""
    out = layout.directory(root)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    order = f" ORDER BY {layout.order_by}" if layout.order_by else ""
    options = [
        "FORMAT parquet",
        f"COMPRESSION {layout.compression}",
        f"ROW_GROUP_SIZE {layout.row_group_size}",
    ]
    if layout.partition_by:
        target = out.as_posix()
        options.append(f"PARTITION_BY ({', '.join(layout.partition_by)})")
        options.append("OVERWRITE_OR_IGNORE")
    else:
        target = (out / "orders.parquet").as_posix()
    con.execute(f"COPY (SELECT * FROM src_orders{order}) TO '{target}' ({', '.join(options)})")
    return out


def write_dimensions(con: duckdb.DuckDBPyConnection, root: Path) -> dict[str, str]:
    """Write customers/products as single Parquet files; return name -> scan expression."""
    dim_dir = Path(root) / "dims"
    dim_dir.mkdir(parents=True, exist_ok=True)
    exprs = {}
    for name in ("customers", "products"):
        path = (dim_dir / f"{name}.parquet").as_posix()
        con.execute(f"COPY src_{name} TO '{path}' (FORMAT parquet)")
        exprs[name] = f"read_parquet('{path}')"
    return exprs


def layout_stats(con: duckdb.DuckDBPyConnection, layout: Layout, root: Path) -> dict:
    """Files, row groups, rows and bytes on disk for a written layout."""
    files = sorted(layout.directory(root).rglob("*.parquet"))
    glob = (
        f"{layout.directory(root).as_posix()}/**/*.parquet"
        if layout.partition_by
        else files[0].as_posix()
    )
    row_groups, rows = con.execute(
        "SELECT count(*), coalesce(sum(n), 0) FROM ("
        " SELECT file_name, row_group_id, any_value(row_group_num_rows) AS n"
        f" FROM parquet_metadata('{glob}') GROUP BY ALL)"
    ).fetchone()
    return {
        "layout": layout.name,
        "files": len(files),
        "row_groups": int(row_groups),
        "rows": int(rows),
        "size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 2),
    }
