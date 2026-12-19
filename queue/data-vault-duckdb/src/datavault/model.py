"""Declarative Data Vault model: hubs, links, satellites and source mappings.

Everything the loader does (DDL, staging hashes, insert statements) is generated from these
definitions, so adding a new satellite is a few lines of metadata instead of new SQL.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

Column = tuple[str, str]  # (name, SQL type)


@dataclass(frozen=True)
class Hub:
    """A list of unique business keys for one core business concept."""

    name: str
    hash_key: str
    business_key: str


@dataclass(frozen=True)
class Link:
    """A unique relationship between two or more hubs."""

    name: str
    hash_key: str
    hubs: tuple[Hub, ...]


@dataclass(frozen=True)
class Satellite:
    """Descriptive, historised attributes of a hub or link (insert-only, one row per change)."""

    name: str
    parent: Hub | Link
    attributes: tuple[Column, ...]

    @property
    def parent_hash_key(self) -> str:
        return self.parent.hash_key

    @property
    def attribute_names(self) -> list[str]:
        return [name for name, _ in self.attributes]


Entity = Hub | Link | Satellite


@dataclass(frozen=True)
class Source:
    """A source feed and the vault entities it populates."""

    name: str
    record_source: str
    columns: tuple[Column, ...]
    targets: tuple[Entity, ...]

    @property
    def column_names(self) -> set[str]:
        return {name for name, _ in self.columns}

    def hubs(self) -> list[Hub]:
        """All hubs whose hash key is needed in staging (directly or via links)."""
        seen: dict[str, Hub] = {}
        for target in self.targets:
            parents: tuple[Hub, ...] = ()
            if isinstance(target, Hub):
                parents = (target,)
            elif isinstance(target, Link):
                parents = target.hubs
            elif isinstance(target, Satellite) and isinstance(target.parent, Hub):
                parents = (target.parent,)
            elif isinstance(target, Satellite):
                parents = target.parent.hubs
            for hub in parents:
                seen.setdefault(hub.name, hub)
        return list(seen.values())

    def links(self) -> list[Link]:
        seen: dict[str, Link] = {}
        for target in self.targets:
            if isinstance(target, Link):
                seen.setdefault(target.name, target)
            elif isinstance(target, Satellite) and isinstance(target.parent, Link):
                seen.setdefault(target.parent.name, target.parent)
        return list(seen.values())

    def satellites(self) -> list[Satellite]:
        return [t for t in self.targets if isinstance(t, Satellite)]

    def validate(self) -> None:
        """Fail fast if a target needs a column the source does not deliver."""
        needed: set[str] = {hub.business_key for hub in self.hubs()}
        for sat in self.satellites():
            needed.update(sat.attribute_names)
        missing = sorted(needed - self.column_names)
        if missing:
            raise ValueError(f"source {self.name!r} is missing columns: {missing}")


# --------------------------------------------------------------------------- raw vault
HUB_CUSTOMER = Hub("hub_customer", "customer_hk", "customer_id")
HUB_PRODUCT = Hub("hub_product", "product_hk", "product_code")
HUB_ORDER = Hub("hub_order", "order_hk", "order_id")

LINK_ORDER_CUSTOMER = Link("link_order_customer", "order_customer_hk", (HUB_ORDER, HUB_CUSTOMER))
LINK_ORDER_PRODUCT = Link("link_order_product", "order_product_hk", (HUB_ORDER, HUB_PRODUCT))

SAT_CUSTOMER_CRM = Satellite(
    "sat_customer_crm",
    HUB_CUSTOMER,
    (("full_name", "VARCHAR"), ("email", "VARCHAR"), ("city", "VARCHAR"), ("segment", "VARCHAR")),
)
SAT_PRODUCT_CATALOG = Satellite(
    "sat_product_catalog",
    HUB_PRODUCT,
    (("product_name", "VARCHAR"), ("category", "VARCHAR"), ("list_price", "DECIMAL(10,2)")),
)
SAT_ORDER_SHOP = Satellite(
    "sat_order_shop",
    HUB_ORDER,
    (("order_ts", "TIMESTAMP"), ("status", "VARCHAR"), ("channel", "VARCHAR")),
)
SAT_ORDER_LINE = Satellite(
    "sat_order_line",
    LINK_ORDER_PRODUCT,
    (("quantity", "INTEGER"), ("unit_price", "DECIMAL(10,2)")),
)

HUBS = (HUB_CUSTOMER, HUB_PRODUCT, HUB_ORDER)
LINKS = (LINK_ORDER_CUSTOMER, LINK_ORDER_PRODUCT)
SATELLITES = (SAT_CUSTOMER_CRM, SAT_PRODUCT_CATALOG, SAT_ORDER_SHOP, SAT_ORDER_LINE)

SOURCES = (
    Source(
        "crm_customers",
        "CRM",
        (
            ("customer_id", "VARCHAR"),
            ("full_name", "VARCHAR"),
            ("email", "VARCHAR"),
            ("city", "VARCHAR"),
            ("segment", "VARCHAR"),
        ),
        (HUB_CUSTOMER, SAT_CUSTOMER_CRM),
    ),
    Source(
        "catalog_products",
        "PIM",
        (
            ("product_code", "VARCHAR"),
            ("product_name", "VARCHAR"),
            ("category", "VARCHAR"),
            ("list_price", "DECIMAL(10,2)"),
        ),
        (HUB_PRODUCT, SAT_PRODUCT_CATALOG),
    ),
    Source(
        "shop_orders",
        "SHOP",
        (
            ("order_id", "VARCHAR"),
            ("customer_id", "VARCHAR"),
            ("product_code", "VARCHAR"),
            ("order_ts", "TIMESTAMP"),
            ("status", "VARCHAR"),
            ("channel", "VARCHAR"),
            ("quantity", "INTEGER"),
            ("unit_price", "DECIMAL(10,2)"),
        ),
        (
            HUB_ORDER,
            HUB_CUSTOMER,
            HUB_PRODUCT,
            LINK_ORDER_CUSTOMER,
            LINK_ORDER_PRODUCT,
            SAT_ORDER_SHOP,
            SAT_ORDER_LINE,
        ),
    ),
)
SOURCES_BY_NAME = {s.name: s for s in SOURCES}


# --------------------------------------------------------------------------- DDL
def hub_ddl(hub: Hub) -> str:
    return (
        f"CREATE TABLE IF NOT EXISTS {hub.name} (\n"
        f"  {hub.hash_key} VARCHAR PRIMARY KEY,\n"
        f"  {hub.business_key} VARCHAR NOT NULL,\n"
        "  load_dts TIMESTAMP NOT NULL,\n"
        "  record_source VARCHAR NOT NULL\n)"
    )


def link_ddl(link: Link) -> str:
    hub_cols = "".join(f"  {h.hash_key} VARCHAR NOT NULL,\n" for h in link.hubs)
    return (
        f"CREATE TABLE IF NOT EXISTS {link.name} (\n"
        f"  {link.hash_key} VARCHAR PRIMARY KEY,\n{hub_cols}"
        "  load_dts TIMESTAMP NOT NULL,\n"
        "  record_source VARCHAR NOT NULL\n)"
    )


def satellite_ddl(sat: Satellite) -> str:
    attrs = "".join(f"  {name} {typ},\n" for name, typ in sat.attributes)
    return (
        f"CREATE TABLE IF NOT EXISTS {sat.name} (\n"
        f"  {sat.parent_hash_key} VARCHAR NOT NULL,\n"
        "  load_dts TIMESTAMP NOT NULL,\n"
        "  hashdiff VARCHAR NOT NULL,\n"
        f"{attrs}"
        "  record_source VARCHAR NOT NULL,\n"
        f"  PRIMARY KEY ({sat.parent_hash_key}, load_dts)\n)"
    )


AUDIT_DDL = """CREATE TABLE IF NOT EXISTS load_audit (
  source VARCHAR NOT NULL,
  load_dts TIMESTAMP NOT NULL,
  target VARCHAR NOT NULL,
  rows_staged BIGINT NOT NULL,
  rows_inserted BIGINT NOT NULL,
  loaded_at TIMESTAMP NOT NULL DEFAULT current_timestamp
)"""


def create_raw_vault(con: duckdb.DuckDBPyConnection) -> None:
    """Create all raw-vault tables and the audit table (idempotent)."""
    for source in SOURCES:
        source.validate()
    for hub in HUBS:
        con.execute(hub_ddl(hub))
    for link in LINKS:
        con.execute(link_ddl(link))
    for sat in SATELLITES:
        con.execute(satellite_ddl(sat))
    con.execute(AUDIT_DDL)
