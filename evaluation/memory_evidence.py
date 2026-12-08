"""Offline projections for fidelity metrics, audit and blank human-review sheets."""

from dataclasses import asdict
import random

from agent.extraction_audit import extraction_diagnostics


SAMPLE_SEED = 20261025


def evidence_artifacts(changes, operations, gaps, *, seed: int = SAMPLE_SEED, limit: int = 50, source_path: str = "") -> dict:
    """Project final graph records and deterministically sample relations/events.

    No graph, workspace or model is accessed. Human semantic labels remain empty;
    cognitive status and host verification labels are copied from the final log.
    """
    cells = {(cell["kind"], cell["uid"]): cell for change in changes for cell in change.graph_projection}
    candidates = _sample_candidates(changes, cells, source_path)
    selected = random.Random(seed).sample(candidates, min(limit, len(candidates)))
    return {"metrics": extraction_diagnostics(changes, operations, gaps).record(),
            "audit": list(operations),
            "records": [asdict(change) for change in changes],
            "sample_metadata": {"seed": seed, "candidate_count": len(candidates),
                                "population": "New events plus ordinary relations; participant edges grouped under events"},
            "samples": [{**row, "label": "", "reason": "", "notes": ""} for row in selected]}


def _sample_candidates(changes, cells, source_path):
    result = []
    for change in changes:
        event = type(change).__name__ == "EntityCreated" and change.type == "事件"
        relation = type(change).__name__ == "EdgeCreated" and change.relation != "PARTICIPATED_IN"
        if not (event or relation):
            continue
        cell = cells[("entity" if event else "fact", change.uid)]
        refs = change.assertion.get("references", [])
        result.append({"chapter": refs[0]["chapter"] if refs else 0, "kind": "event" if event else "relation",
                       "uid": cell["uid"], "change_id": change.change_id, "source_path": source_path,
                       "source": cell["source"], "target": cell["target"], "relation": cell["relation"],
                       **cell["properties"], "participants": [c for c in cells.values() if c["kind"] == "fact"
                           and c["relation"] == "PARTICIPATED_IN" and c["target"] == cell["uid"]] if event else []})
    return sorted(result, key=lambda row: (row["chapter"], row["kind"], row["change_id"], row["uid"]))


def evidence_sample_markdown(artifacts: dict) -> str:
    """Render status/labels alongside blank columns reserved for the human reviewer."""
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| uid | 名称/说明 | 认知状态 | 说话人 | 未核实 | 人工标签 | 理由 | 备注 |",
             "|---|---|---|---|---|---|---|---|"]
    for row in artifacts["samples"]:
        fields = [row["uid"], row.get("name") or row.get("description", ""), row.get("status", ""),
                  row.get("speaker", ""), ",".join(tag for tag in ("text_status", "name_status")
                                                  if row.get(tag) == "unverified"), "", "", ""]
        lines.append("| " + " | ".join(escape(value) for value in fields) + " |")
    return "\n".join(lines) + "\n"
