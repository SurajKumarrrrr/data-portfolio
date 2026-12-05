"""Contract definitions. Importing this package registers every contract version."""

from datacontracts.registry import ContractRegistry

REGISTRY = ContractRegistry()

from datacontracts.contracts import order_events  # noqa: E402,F401  (registers models)

__all__ = ["REGISTRY"]
