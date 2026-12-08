"""Deterministic extraction diagnostics over transaction projections and audit rows."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
from typing import Protocol

from graphMemory.extraction import GraphSnapshot


class ExtractionProjection(Protocol):
    """Read only the caller-owned current transaction and its chapter preimage."""

    baseline: GraphSnapshot
    expected: GraphSnapshot


@dataclass(frozen=True)
class ExtractionDiagnostics:
    """Counts distinguish stored inferred statements from text-review verdicts.

    Unverified counts measure labelled objects; citation counts measure reviewed
    fields. Orphans and residual gaps are observations, never deletion requests.
    """

    cognitive_counts: dict[str, int]
    inferred_count: int
    review_inferred_count: int
    unverified_count: int
    unverified_name_count: int
    incomplete_citation_count: int
    orphan_new_entities: tuple[dict, ...]
    remaining_coverage_gaps: dict

    def record(self) -> dict:
        return asdict(self)


def orphan_entities(log: ExtractionProjection) -> list[dict]:
    """Find newly created non-events with one evidence sentence and no chapter edge.

    Only the caller's current transaction is read. Historical entities and edges
    untouched by this chapter do not qualify as new participation. No mutation or
    deletion occurs.
    """
    touched = [c for key, c in log.expected.items() if c.kind == "fact" and log.baseline.get(key) != c]
    connected = {uid for c in touched for uid in (c.source, c.target)}
    result = []
    for key, cell in sorted(log.expected.items()):
        if cell.kind != "entity" or key in log.baseline or cell.properties.get("type") == "事件" or cell.uid in connected:
            continue
        refs = json.loads(cell.properties.get("evidence", "[]"))
        sentences = {(ref["chapter"], ref.get("revision", ""), number)
                     for field in ("origin_evidence", "evidence", "summary_evidence")
                     for ref in json.loads(cell.properties.get(field, "[]")) for number in ref["sentences"]}
        if len(sentences) == 1:
            result.append({"uid": cell.uid, "name": cell.properties.get("name", ""), "evidence": refs,
                           "status": cell.properties.get("status", ""), "action": "retained"})
    return result


def extraction_diagnostics(changes, operations, gaps) -> ExtractionDiagnostics:
    """Summarize final cells once per identity, avoiding operation-flow double counts."""
    from graphMemory.assertions import project_assertions
    cells = {(cell["kind"], cell["uid"]): cell for change in changes for cell in change.graph_projection}
    counts = Counter(row["status"] for cell in cells.values()
                     for row in project_assertions(cell["kind"], cell["uid"], cell["properties"])
                     if row["part"] not in {"origin", "summary", "end"} and not row["part"].endswith("_end")
                     and row["status"])
    return ExtractionDiagnostics(dict(counts), counts["inferred"],
        sum(row.get("operation") == "text_review_inferred" for row in operations),
        sum(any(cell["properties"].get(tag) == "unverified" for tag in ("name_status", "text_status")) for cell in cells.values()),
        sum(cell["properties"].get("name_status") == "unverified" for cell in cells.values()),
        sum(row.get("operation") == "text_review_citation_incomplete" for row in operations),
        tuple({key: value for key, value in row.items() if key != "operation"} for row in operations
              if row.get("operation") == "orphan_new_entity"), dict(gaps))


def assertion_label(properties: dict) -> str:
    """Render cognition, claimed speaker and unverified labels without source prose."""
    labels = [properties.get("status", "")]
    if properties.get("status") == "claimed":
        labels.append("speaker=" + properties.get("speaker", ""))
    labels.extend(tag + "=unverified（未核实）" for tag in ("text_status", "name_status")
                  if properties.get(tag) == "unverified")
    return "[" + "；".join(label for label in labels if label) + "]" if any(labels) else ""
