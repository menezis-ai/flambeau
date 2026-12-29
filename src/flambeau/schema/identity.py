# SPDX-License-Identifier: Apache-2.0
"""Core Memgraph identity registry (extensible via SchemaPlugin SPI)."""

from __future__ import annotations

from dataclasses import dataclass

from ..spi import PluginRegistry

IDENTITY_REVISION = 11


@dataclass(frozen=True)
class Identity:
    name: str
    label: str
    keys: tuple[str, ...] = ("id",)
    inbound: tuple[str, ...] = ()
    outbound: tuple[str, ...] = ()
    scope: str = "workspace"

    @property
    def wildcard(self) -> bool:
        return self.label.endswith("*")

    def concrete_labels(
        self,
        workspace: str,
        known_labels: set[str],
        folder_ids: tuple[str, ...] | list[str] = (),
    ) -> list[str]:
        if not self.wildcard:
            return [self.label.format(ws=workspace)]
        prefix = self.label[:-1].format(ws=workspace)
        if self.scope == "folder":
            return sorted(prefix + folder_id for folder_id in set(folder_ids))
        return sorted(label for label in known_labels if label.startswith(prefix))


CORE_IDENTITIES: tuple[Identity, ...] = (
    Identity("folder", "Folder_{ws}", inbound=("MEMBER_OF",)),
    Identity("doc_status", "DocStatus_{ws}", outbound=("MEMBER_OF", "TAGGED_WITH")),
    Identity("chunk", "Chunk_{ws}"),
    Identity("fact_entity", "FactEntity_{ws}"),
    Identity("fact_relation", "FactRelation_{ws}"),
    Identity("kv", "KV_{ws}_*", scope="namespace"),
    Identity("ingestion_job", "IngestionJob_{ws}"),
    Identity("document_lock", "DocumentLock_{ws}"),
    Identity("schema_version", "SchemaVersion_{ws}"),
    Identity("schema_lease", "SchemaLease_{ws}"),
)


def all_identities(plugins: PluginRegistry | None = None) -> tuple[Identity, ...]:
    items = list(CORE_IDENTITIES)
    if plugins is not None:
        for plugin in plugins.schema_plugins:
            items.extend(plugin.identities())
    return tuple(items)
