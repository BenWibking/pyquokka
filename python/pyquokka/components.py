from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .errors import ComponentError


def build_identity() -> dict[str, Any]:
    from . import _native

    return json.loads(_native.runtime_identity_json())


@dataclass(frozen=True)
class NativeComponent:
    contract: Any


class ComponentCatalog:
    """The immutable set of components compiled into this PyQuokka build."""

    def __init__(self) -> None:
        from . import _native

        self._components = {
            component_id: NativeComponent(contract=contract)
            for component_id, contract in _native.compiled_component_contracts().items()
        }
        self._plugins = tuple(_native.compiled_source_plugin_records())

    def components(self) -> dict[str, NativeComponent]:
        return dict(self._components)

    def resolve(self, component_id: str) -> NativeComponent:
        if component_id not in self._components:
            available = ", ".join(sorted(self._components)) or "none"
            raise ComponentError(
                f"component {component_id!r} is not compiled into this build; "
                f"available components: {available}"
            )
        return self._components[component_id]

    def provenance_records(self) -> list[dict[str, Any]]:
        return [
            {
                "id": record["id"],
                "version": record["version"],
                "components": list(record["components"]),
            }
            for record in self._plugins
        ]
