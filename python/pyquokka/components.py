from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .contracts import ComponentContract
from .errors import ComponentError


def build_identity() -> dict[str, Any]:
    from . import _native

    return json.loads(_native.runtime_identity_json())


@dataclass(frozen=True)
class NativeComponent:
    contract: ComponentContract
    api_pointer: int


class ComponentCatalog:
    """The immutable set of components compiled into this PyQuokka build."""

    def __init__(self) -> None:
        from . import _native

        components: dict[str, NativeComponent] = {}
        for record in _native.compiled_component_records():
            component_id = str(record["component_id"])
            if component_id in components:
                raise ComponentError(
                    f"component {component_id} is compiled more than once"
                )
            components[component_id] = NativeComponent(
                contract=ComponentContract.from_dict(component_id, record["contract"]),
                api_pointer=int(record["api_pointer"]),
            )
        self._components = components
        self._plugins = tuple(
            sorted(
                (
                    {
                        "id": str(record["id"]),
                        "version": str(record["version"]),
                        "components": sorted(str(item) for item in record["components"]),
                    }
                    for record in _native.compiled_source_plugin_records()
                ),
                key=lambda record: record["id"],
            )
        )
        declared = {
            component_id
            for record in self._plugins
            for component_id in record["components"]
        }
        if declared != set(components):
            raise ComponentError(
                "compiled source-plugin provenance does not match the component catalog"
            )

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
