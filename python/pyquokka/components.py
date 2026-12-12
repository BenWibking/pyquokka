from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ._backend import native_backend
from .errors import ComponentError


def build_identity(dimension: int | None = None) -> dict[str, Any]:
    """Return the build identity of the selected backend."""
    return json.loads(native_backend(dimension).runtime_identity_json())


@dataclass(frozen=True)
class NativeComponent:
    contract: Any


class ComponentCatalog:
    """The immutable set of components compiled into this PyQuokka build."""

    def __init__(self, dimension: int | None = None) -> None:
        self.backend = native_backend(dimension)

        self._components = {
            component_id: NativeComponent(contract=contract)
            for component_id, contract in self.backend.compiled_component_contracts().items()
        }
        self._plugins = tuple(self.backend.compiled_source_plugin_records())

    def components(self) -> dict[str, NativeComponent]:
        return dict(self._components)

    def resolve(self, component_id: str) -> NativeComponent:
        if component_id not in self._components:
            available = ", ".join(sorted(self._components)) or "none"
            raise ComponentError(
                f"component {component_id!r} is not compiled into the {self.backend.spacedim}D backend; "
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
