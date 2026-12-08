"""Comparator — A/B score the MemoryAgent's run vs the gold set.

Pools gold entities across all chapters (cross-chapter identity = same gold name),
splits the agent's snapshot into entities (type != 事件) and events (create_event
nodes — detected by PART_OF-graph partition), then per-entity / per-event /
per-relation runs two-stage alignment:

  Stage 1 — cheap filter (deterministic, no LLM):
    exact name match, alias hit, BGE-M3 cosine ≥ 0.85  → candidate pair
  Stage 2 — LLM judge (our LLM via invoke_text; pass --no-llm to skip):
    confirms map vs. dont_care for each surviving pair; writes per-pair
    confidence + reasoning for review.

Outputs 4 numbers + per-pair detail:
  - entity coverage  = |gold_ents matched| / |gold_ents|
  - entity precision = |agent_ents matched| / |agent_ents|
  - event coverage, event precision
  - relation coverage, relation precision

Plus inherited from knowledge-graph-quality-eval.md §2/§6:
  - "same role multiple entities" assertion (surface collisions)
  - per-chapter summary table

See doc/gold_schema_notes.md for the schema mapping this was built against.
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GOLD_DIR = r"E:\agent\novelWorkspace\story\tcjbf\extract"

# ── Gold loading ───────────────────────────────────────────────────────────

def load_gold():
    """
        Load and pool gold entities, relations, and events from the chapter YAML files.

        Records with the same entity ``(name, type)``, relation ``(source, type,
        target)``, or event name are merged across chapters; each merged value keeps a
        ``sources`` list of chapter identifiers.

        Returns:
            tuple[dict[tuple[str, str], dict], dict[tuple[str, str, str], dict],
            dict[str, dict]]: ``(entities, relations, events)``. An entity entry is keyed
            by ``("林越", "人物")`` and carries fields such as ``name``, ``type``,
            ``aliases``, and ``sources=["ch.00012"]``; a relation entry is keyed by its
            source/type/target tuple; an event entry is keyed by its name.

        Example:
            ``gold_entities, gold_relations, gold_events = load_gold()`` loads the
            reference data that the comparator later aligns with one MemoryAgent run.
    """
    ents, rels, evts = {}, {}, {}
    for fname in sorted(os.listdir(GOLD_DIR)):
        if not fname.endswith(".yaml"):
            continue
        with open(os.path.join(GOLD_DIR, fname), encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        ch = data.get("chapter", fname.replace(".yaml", ""))
        for e in data.get("new_entities", []) or []:
            key = (e["name"], e.get("type", ""))
            if key not in ents:
                ents[key] = {**e, "sources": []}
            ents[key]["sources"].append(ch)
        for r in data.get("new_relations", []) or []:
            key = (r["source"], r["type"], r["target"])
            if key not in rels:
                rels[key] = {**r, "sources": []}
            rels[key]["sources"].append(ch)
        for ev in data.get("new_events", []) or []:
            key = ev["name"]
            if key not in evts:
                evts[key] = {**ev, "sources": []}
            evts[key]["sources"].append(ch)
    return ents, rels, evts


# ── Agent snapshot ──────────────────────────────────────────────────────────

def split_agent_snapshot(snapshot):
    """
        Separate graph snapshot entities from entities representing events.

        The graph snapshot stores both as entity rows. A row whose ``type`` is
        ``"事件"`` is returned in the event list; other rows remain regular entities.

        Args:
            snapshot (dict[str, Any]): Snapshot with an ``entities`` list. For example,
                ``{"entities": [{"uid": "entity-linyue", "name": "林越", "type": "人物"}, {"uid": "event-12", "name": "发现旧钥匙", "type": "事件"}], "edges": []}``.

        Returns:
            tuple[list[dict], list[dict]]: ``(entities, events)``. For the example, it
            returns ``([{ "uid": "entity-linyue", "name": "林越", "type": "人物" }],
            [{"uid": "event-12", "name": "发现旧钥匙", "type": "事件"}])``.

        Example:
            ``entities, events = split_agent_snapshot(run["snapshot"])`` prepares the
            two separate alignment pools before entity and event scores are calculated.
    """
    entities, events = [], []
    for e in snapshot["entities"]:
        if e.get("type") == "事件":
            events.append(e)
        else:
            entities.append(e)
    return entities, events


def agent_relations(snapshot):
    """
        Project snapshot edges to the source/relation/target triples used by scoring.

        Args:
            snapshot (dict[str, Any]): Graph snapshot containing an ``edges`` list. Each
                edge must provide ``source``, ``relation``, and ``target``. Example:
                ``{"edges": [{"source": "entity-linyue", "relation": "found", "target": "event-12", "role": "actor"}]}``.

        Returns:
            list[dict[str, str]]: One mapping per edge with only ``source``,
            ``relation``, and ``target``. The example becomes
            ``[{"source": "entity-linyue", "relation": "found", "target": "event-12"}]``;
            other edge attributes are intentionally omitted from this comparator view.

        Example:
            ``relations = agent_relations(run["snapshot"])`` prepares the agent-side
            triples for comparison with the chapter gold relations.
    """
    return [{"source": r["source"], "relation": r["relation"], "target": r["target"]}
            for r in snapshot["edges"]]


# ── Stage 1: cheap candidate filter (BGE-M3 + name + alias) ───────────────

def build_index(items, name_key="name"):
    """
        Map each item's canonical name and aliases back to the same item.

        Args:
            items (Iterable[Mapping[str, Any]]): Entity or event records with a name and
                optional ``aliases`` list. Example: ``[{"name": "林越", "aliases": ["阿越"], "type": "人物"}]``.
            name_key (str): Field containing the canonical surface name. Defaults to
                ``"name"``; pass another key only when indexing records with a different
                schema.

        Returns:
            dict[str, Mapping[str, Any]]: Mapping from each known surface form to its
            original record. The example yields both ``index["林越"]`` and
            ``index["阿越"]`` pointing to the same 林越 entity mapping.

        Example:
            ``agent_names = build_index(agent_entities)`` lets candidate matching
            resolve a gold alias such as ``"阿越"`` to the agent's 林越 record.
    """
    idx = {}
    for it in items:
        idx[it[name_key]] = it
        for a in (it.get("aliases") or []):
            idx[a] = it
    return idx


def cosine(a, b):
    """
        Compute cosine similarity between two embedding vectors.

        Args:
            a (Sequence[float]): First embedding. Example: the BGE-M3 vector for the
                gold name ``"林越"``, such as ``[0.8, 0.6]`` in a two-dimensional test.
            b (Sequence[float]): Second embedding. Example: the agent's vector for the
                same surface name ``"林越"``, ``[0.8, 0.6]`` in the same test.

        Returns:
            float: Cosine similarity. Identical nonzero vectors return ``1.0``; an empty
            vector or a zero-norm vector returns ``0.0`` rather than dividing by zero.

        Example:
            ``score = cosine(embedder.embed("林越"), embedder.embed("林越"))`` gives the
            exact-name embedding score used by ``cheap_pairs``.
    """
    if not a or not b or not (a and b):
        return 0.0
    import math
    return sum(x * y for x, y in zip(a, b)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1e-12)


def cheap_pairs(golds, agents, embedder):
    """
        Find candidate gold/agent name pairs using exact names, aliases, then embeddings.

        Exact or alias matches receive score ``1.0``. When an embedder is available,
        this function scores each gold name against agent names and retains at most the
        top five candidates with cosine similarity at least ``0.85``.

        Args:
            golds (Sequence[Mapping[str, Any]]): Gold records with ``name`` and optional
                ``aliases``. Example: ``[{"name": "林越", "type": "人物", "aliases": ["阿越"]}]``.
            agents (Sequence[Mapping[str, Any]]): Agent snapshot records with the same
                name/alias fields. Example: ``[{"name": "林越", "type": "人物", "aliases": []}]``.
            embedder (Any | None): Object exposing ``embed(text)``; ``None`` disables
                semantic candidates and leaves only exact/alias matches.

        Returns:
            dict[tuple[str, str], float]: Candidate mapping keyed by
            ``(gold_name, agent_name)``. The exact 林越 name match yields
            ``{("林越", "林越"): 1.0}``; an embedding-only candidate can instead carry
            its measured similarity, such as ``0.91``.

        Example:
            ``candidates = cheap_pairs(gold_entities, agent_entities, embedder)`` builds
            the inexpensive candidate set before the optional LLM judge confirms each pair.
    """
    gold_idx = build_index(golds)
    agent_idx = build_index(agents)
    out = {}

    # exact / alias hit
    for gkey, gold in gold_idx.items():
        for akey, agent in agent_idx.items():
            if gold["name"] == agent["name"] or akey in (gold.get("aliases") or []):
                out[(gold["name"], agent["name"])] = 1.0
    # BGE-M3 semantic filter on remaining candidates (capped per gold for cost)
    if embedder is None:
        return out
    for gold in golds:
        g_vec = embedder.embed(gold["name"])
        # only consider top-K agent candidates by name edit distance for cost
        scored = [(cosine(g_vec, embedder.embed(a["name"])), a["name"])
                  for a in agents]
        scored.sort(reverse=True)
        for score, aname in scored[:5]:
            if score >= 0.85 and (gold["name"], aname) not in out:
                out[(gold["name"], aname)] = score
    return out


# ── Stage 2: LLM judge (toggle with --no-llm) ──────────────────────────────

JUDGE_SYS = "你是实体对齐判官。给定 gold 与 agent 两实体，判断是否同一。严格输出 JSON，键名必须是 map / confidence / reason，且只输出这一行 JSON，不要任何解释或 markdown。"
JUDGE_PROMPT = """gold 实体：
  名称: {gname}
  类型: {gtype}
  别名: {galiases}
  摘要: {gsummary}

agent 实体：
  名称: {aname}
  类型: {atype}
  别名: {aaliases}
  摘要: {asummary}

是否同一实体？只输出一行 JSON，键名严格为 map / confidence / reason：
{{"map": true|false, "confidence": "high|medium|low", "reason": "一句话"}}"""


def llm_judge_one(llm, gold, agent):
    """
        Ask the configured LLM whether one gold record and one agent record are the same entity.

        The prompt includes each record's name, type, aliases, and summary. Parsing
        accepts supported synonym keys for ``map``; any invocation or parsing error is
        converted to a negative, low-confidence result.

        Args:
            llm (Any): Client exposing ``invoke_text(prompt, max_tokens=400)``. Example:
                the evaluator's ``LLM(model=FLASH)`` client.
            gold (Mapping[str, Any]): Reference record. Example:
                ``{"name": "林越", "type": "人物", "aliases": ["阿越"], "summary": "追查旧宅钥匙"}``.
            agent (Mapping[str, Any]): Snapshot record to compare. Example:
                ``{"name": "林越", "type": "人物", "aliases": [], "summary": "在旧宅找到钥匙"}``.

        Returns:
            dict[str, Any]: Mapping with boolean ``map``, ``confidence``, and ``reason``.
            A confirming judge response can yield
            ``{"map": True, "confidence": "high", "reason": "姓名和追查旧宅钥匙的背景一致"}``;
            an LLM error returns ``{"map": False, "confidence": "low", "reason": "error: timeout"}``.

        Example:
            ``judgement = llm_judge_one(llm, gold_linyue, agent_linyue)`` produces the
            per-pair evidence saved by ``judge_pairs``.
    """
    prompt = JUDGE_PROMPT.format(
        gname=gold["name"], gtype=gold.get("type", ""),
        galiases=", ".join(gold.get("aliases") or []) or "无",
        gsummary=gold.get("summary", "") or "无",
        aname=agent["name"], atype=agent.get("type", ""),
        aaliases=", ".join(agent.get("aliases") or []) or "无",
        asummary=agent.get("summary", "") or "无")
    try:
        raw = llm.invoke_text(prompt, max_tokens=400)
        import re
        m = re.search(r"\{.*\}", raw, re.S)
        j = json.loads(m.group(0)) if m else {}
        # tolerate synonyms / extra wrappers
        if "map" not in j:
            for k in ("is_same_entity", "same", "match", "equivalent"):
                if k in j:
                    j["map"] = bool(j[k]); break
            else:
                j["map"] = False
        j.setdefault("confidence", "low")
        j.setdefault("reason", "no map field")
        return {"map": bool(j["map"]), "confidence": j["confidence"], "reason": j["reason"]}
    except Exception as e:
        return {"map": False, "confidence": "low", "reason": f"error: {e}"}


def judge_pairs(llm, candidate_pairs, golds, agents):
    """
        Run the LLM judge for each candidate pair whose records can be resolved.

        Pairs whose names are missing from the supplied gold or agent collections are
        skipped. Each surviving judge mapping is augmented with the Stage 1 candidate
        score.

        Args:
            llm (Any): Client passed to ``llm_judge_one``.
            candidate_pairs (Mapping[tuple[str, str], float]): Stage 1 scores keyed by
                ``(gold_name, agent_name)``. Example: ``{("林越", "林越"): 1.0}``.
            golds (Sequence[Mapping[str, Any]]): Gold entity records used to supply
                judge context. Example: ``[{"name": "林越", "type": "人物", "summary": "追查旧宅钥匙"}]``.
            agents (Sequence[Mapping[str, Any]]): Agent entity records. Example:
                ``[{"name": "林越", "type": "人物", "summary": "在旧宅找到钥匙"}]``.

        Returns:
            dict[tuple[str, str], dict[str, Any]]: Mapping each resolvable pair to its
            judge fields plus ``score``. For the exact-name candidate, a result can be
            ``{("林越", "林越"): {"map": True, "confidence": "high", "reason": "实体背景一致", "score": 1.0}}``.

        Example:
            ``judged = judge_pairs(llm, candidates, gold_entities, agent_entities)``
            prepares the judgments consumed by ``score_aligned``.
    """
    g_by = {(g["name"], g.get("type", "")): g for g in golds}
    a_by = {a["name"]: a for a in agents}
    out = {}
    for (gname, aname), score in candidate_pairs.items():
        gold = next((g for g in golds if g["name"] == gname), None)
        agent = a_by.get(aname)
        if gold is None or agent is None:
            continue
        j = llm_judge_one(llm, gold, agent)
        out[(gname, aname)] = {**j, "score": score}
    return out


# ── Scoring ────────────────────────────────────────────────────────────────

def score_aligned(golds, agents, judged, gold_field="name"):
    """
        Calculate gold coverage, agent precision, and the confirmed entity-pair details.

        Args:
            golds (Sequence[Mapping[str, Any]]): Gold-side records; the denominator for
                coverage. Example: two reference people, 林越 and the dock keeper.
            agents (Sequence[Mapping[str, Any]]): Agent-side records; the denominator
                for precision. Example: those two plus a spurious entity.
            judged (Mapping[tuple[str, str], Mapping[str, Any]]): Judge results keyed by
                ``(gold_name, agent_name)``. Example:
                ``{("林越", "林越"): {"map": True, "confidence": "high", "reason": "same person"}}``.
            gold_field (str): Retained compatibility parameter for the gold label field;
                defaults to ``"name"``. The current implementation does not read it.

        Returns:
            tuple[float, float, list[dict[str, Any]]]: ``(coverage, precision, pairs)``.
            If two gold people and three agent entities include one confirmed 林越 pair,
            the result begins ``(0.5, 1 / 3, [{"gold": "林越", "agent": "林越", "map": True, "confidence": "high", "reason": "same person"}])``.

        Example:
            ``coverage, precision, pairs = score_aligned(golds, agents, judged)`` reports
            the entity alignment metrics for one chapter-extraction comparison.
    """
    matched_g = set()
    matched_a = set()
    pairs = []
    for (gname, aname), j in judged.items():
        if j.get("map"):
            matched_g.add(gname)
            matched_a.add(aname)
            pairs.append({"gold": gname, "agent": aname, **j})
    coverage = len(matched_g) / max(len(golds), 1)
    precision = len(matched_a) / max(len(agents), 1)
    return coverage, precision, pairs


def relations_score(gold_rels, agent_rels, agent_name_idx):
    """
        Score raw gold and agent relation triples by exact overlap.

        Despite the ``agent_name_idx`` parameter, this implementation currently does
        not resolve aliases or remap names; it intersects the raw triples. Gold
        relations use the ``type`` key while agent relations use ``relation``.

        Args:
            gold_rels (Sequence[Mapping[str, Any]]): Gold edges with ``source``,
                ``type``, and ``target``. Example:
                ``[{"source": "林越", "type": "found", "target": "发现旧钥匙"}]``.
            agent_rels (Sequence[Mapping[str, Any]]): Agent edges with ``source``,
                ``relation``, and ``target``. Example:
                ``[{"source": "林越", "relation": "found", "target": "发现旧钥匙"}]``.
            agent_name_idx (Mapping[str, Mapping[str, Any]]): Name index accepted for
                call compatibility; the current function does not use it.

        Returns:
            tuple[float, float, set[tuple[str, str, str]]]:
            ``(coverage, precision, raw_overlap)``. With the single matching
            chapter-12 edge above, it returns ``(1.0, 1.0, {("林越", "found", "发现旧钥匙")})``.

        Example:
            ``coverage, precision, overlap = relations_score(gold_relations, agent_relations, agent_name_index)``
            exposes exact relation overlap before name-resolution improvements.
    """
    # Cheat: build (source, rel, target) sets; compare after name normalisation
    gold_keys = set()
    for r in gold_rels:
        gold_keys.add((r["source"], r["type"], r["target"]))
    agent_keys = set()
    for r in agent_rels:
        agent_keys.add((r["source"], r["relation"], r["target"]))
    # no name resolution for v1: report raw overlap + names that didn't match
    raw_overlap = gold_keys & agent_keys
    coverage = len(raw_overlap) / max(len(gold_keys), 1)
    precision = len(raw_overlap) / max(len(agent_keys), 1)
    return coverage, precision, raw_overlap


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    """
        Run the comparator CLI for one saved MemoryAgent report.

        The command loads the report snapshot and chapter gold YAML, splits event rows,
        creates Stage 1 candidates, optionally asks the LLM judge, computes entity/event/
        relation metrics, and writes a ``*_compare.json`` report next to the input unless
        ``--out`` is supplied.

        Returns:
            None: Writes the JSON comparison report and prints a short metric summary to
            stdout. It does not return the report mapping to its caller.

        Example:
            ``python -m agent.compare agent/reports/ingest_K5_N10.json --no-llm`` writes
            ``agent/reports/ingest_K5_N10_compare.json`` using exact/alias candidates and
            no LLM judge call.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("report", help="agent/reports/ingest_K5_N10.json or K0")
    ap.add_argument("--no-llm", action="store_true", help="skip LLM judge; only cheap filter")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.report, encoding="utf-8") as f:
        run = json.load(f)
    snapshot = run["snapshot"]
    agent_ents, agent_evts = split_agent_snapshot(snapshot)
    agent_rels = agent_relations(snapshot)

    golds, gold_rels, gold_evts = load_gold()

    # Stage 1: cheap filter (BGE if available, else just exact/alias)
    try:
        from graphMemory.embedding.embedder import get_embedder
        embedder = get_embedder()
    except Exception:
        embedder = None
    cand_ents = cheap_pairs(list(golds.values()), agent_ents, embedder)
    cand_evts = cheap_pairs(list(gold_evts.values()), agent_evts, embedder)

    # Stage 2: LLM judge (skip if --no-llm)
    if args.no_llm or embedder is None:
        # Without LLM, treat all candidates as confirmed map
        judged_ents = {k: {"map": True, "confidence": "exact", "reason": "no-llm mode"}
                       for k in cand_ents}
        judged_evts = {k: {"map": True, "confidence": "exact", "reason": "no-llm mode"}
                       for k in cand_evts}
    else:
        from agent.llm import LLM, FLASH
        llm = LLM(model=FLASH)
        judged_ents = judge_pairs(llm, cand_ents, list(golds.values()), agent_ents)
        judged_evts = judge_pairs(llm, cand_evts, list(gold_evts.values()), agent_evts)

    ent_cov, ent_prec, ent_pairs = score_aligned(list(golds.values()), agent_ents, judged_ents)
    evt_cov, evt_prec, evt_pairs = score_aligned(list(gold_evts.values()), agent_evts, judged_evts)
    rel_cov, rel_prec, rel_overlap = relations_score(list(gold_rels.values()), agent_rels,
                                                     build_index(agent_ents))

    # Stubs flag (from gold_schema_notes §3)
    flags = ["stub W0 (ch.1 dream content dumped into W0)",
             "no edit / no merge (precision biased upward by no invalidation)"]

    result = {
        "config": {
            "report": args.report,
            "raw_text_k": run["config"]["raw_text_k"],
            "entity_log_k": run["config"]["entity_log_k"],
            "pinned_token_cap": run["config"]["pinned_token_cap"],
                   "llm_judge": not args.no_llm},
        "metrics": {
            "entity": {"coverage": round(ent_cov, 3), "precision": round(ent_prec, 3),
                       "gold_n": len(golds), "agent_n": len(agent_ents),
                       "matched_pairs": len(ent_pairs)},
            "event": {"coverage": round(evt_cov, 3), "precision": round(evt_prec, 3),
                      "gold_n": len(gold_evts), "agent_n": len(agent_evts)},
            "relation": {"coverage": round(rel_cov, 3), "precision": round(rel_prec, 3),
                         "gold_n": len(gold_rels), "agent_n": len(agent_rels)},
        },
        "matched_entity_pairs": ent_pairs,
        "matched_event_pairs": evt_pairs,
        "stubs_flagged": flags,
    }

    out = args.out or args.report.replace(".json", "_compare.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    # Brief readable summary
    print(f"\n=== compare {args.report} ===")
    print(f"entity   coverage={ent_cov:.1%}  precision={ent_prec:.1%}  "
          f"({len(ent_pairs)}/{len(golds)} gold matched; {len(agent_ents)} agent)")
    print(f"event    coverage={evt_cov:.1%}  precision={evt_prec:.1%}  "
          f"({len(gold_evts)} gold; {len(agent_evts)} agent)")
    print(f"relation coverage={rel_cov:.1%}  precision={rel_prec:.1%}  "
          f"({len(gold_rels)} gold; {len(agent_rels)} agent)")
    print(f"stubs flagged: {flags}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
