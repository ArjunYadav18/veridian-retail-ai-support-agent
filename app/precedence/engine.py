"""Strict 5-step Annex A Source Precedence Policy Engine.

Exact resolution order (Annex A.2) — NO hidden tie-breakers or scope-specificity overrides:
  Step 1. Applicability: effective_from <= as_of_date AND (effective_to empty OR >= as_of_date)
          AND category/tier scope covers the request (or ALL). Future-dated rules/docs are
          excluded from active answers and surfaced as upcoming changes. Level 5 content is
          informational-only and can never override another source.
  Step 2. Explicit supersession: A source that explicitly supersedes another doc_id or
          doc_id#section replaces it ONLY IF issued at Authority Level 1 or 2.
  Step 3. Authority: Lower numeric authority_level (1 > 2 > 3 > 4) prevails regardless of date.
  Step 4. Recency: Within the same authority level, later effective_from prevails.
  Step 5. Unresolved: If disagreement remains after Steps 1–4, return CONFLICT_FLAGGED,
          cite all competing sources, and advise contacting support.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.retrieval.retriever import RetrievedChunk

CONFLICT_ADVICE = (
    "Conflicting policies could not be resolved under the Source Precedence Policy. "
    "Please contact Veridian Retail India customer support for clarification."
)


@dataclass(frozen=True)
class RuleRecord:
    """A `rule_registry` row joined with its authoritative `sources` metadata."""

    rule_id: str
    description: str
    parameter: str
    operator: str
    value: str
    scope_categories: str
    scope_tiers: str
    effective_from: str
    effective_to: str | None
    source_doc_id: str
    source_section: str
    # Joined from `sources`
    title: str
    authority_level: int
    version: str
    supersedes: str | None
    doc_type: str
    page: int = 1

    def to_applied_rule(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "parameter": self.parameter,
            "operator": self.operator,
            "value": _coerce_display_value(self.value),
            "source_doc_id": self.source_doc_id,
            "source_section": self.source_section,
        }

    def to_citation(self) -> dict[str, Any]:
        return {
            "doc_id": self.source_doc_id,
            "title": self.title,
            "section": self.source_section,
            "page": int(self.page),
            "version": self.version,
            "effective_from": self.effective_from,
        }


@dataclass
class PrecedenceResult:
    """Auditable outcome of applying Annex A Steps 1–5 to a parameter query."""

    parameter: str
    as_of_date: str
    status: str  # "RESOLVED", "CONFLICT_FLAGGED", "NOT_FOUND"
    winner: RuleRecord | None = None
    competing: list[RuleRecord] = field(default_factory=list)
    upcoming: list[RuleRecord] = field(default_factory=list)
    expired: list[RuleRecord] = field(default_factory=list)
    informational: list[RuleRecord] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)
    advice: str | None = None

    def citations(self) -> list[dict[str, Any]]:
        if self.status == "RESOLVED" and self.winner is not None:
            return [self.winner.to_citation()]
        if self.status == "CONFLICT_FLAGGED":
            return [r.to_citation() for r in self.competing]
        return []

    def upcoming_summaries(self) -> list[dict[str, Any]]:
        return [
            {
                "rule_id": r.rule_id,
                "doc_id": r.source_doc_id,
                "title": r.title,
                "section": r.source_section,
                "parameter": r.parameter,
                "value": _coerce_display_value(r.value),
                "effective_from": r.effective_from,
                "effective_to": r.effective_to or "",
                "description": r.description,
            }
            for r in self.upcoming
        ]


@dataclass
class ChunkPrecedenceResult:
    """Auditable outcome of applying Annex A Steps 1–4 to retrieved RAG chunks."""

    as_of_date: str
    active_chunks: list[RetrievedChunk] = field(default_factory=list)
    superseded_chunks: list[RetrievedChunk] = field(default_factory=list)
    upcoming_chunks: list[RetrievedChunk] = field(default_factory=list)
    expired_chunks: list[RetrievedChunk] = field(default_factory=list)
    informational_chunks: list[RetrievedChunk] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)


def _coerce_display_value(raw: str) -> int | float | bool | str:
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw.strip()


def _scope_matches(scope_str: str, target: str | None) -> bool:
    """Return True if `scope_str` ('ALL' or semicolon list) covers `target`."""
    tokens = {t.strip().upper() for t in (scope_str or "").split(";") if t.strip()}
    if not tokens:
        return False
    if target is None:
        return True
    if "ALL" in tokens:
        return True
    return target.strip().upper() in tokens


def _parse_supersedes_targets(supersedes: str | None) -> list[tuple[str, str | None]]:
    """Parse semicolon-separated supersession targets ('DOC-ID' or 'DOC-ID#section')."""
    if not supersedes or not supersedes.strip():
        return []
    targets: list[tuple[str, str | None]] = []
    for raw in supersedes.split(";"):
        tok = raw.strip()
        if not tok:
            continue
        if "#" in tok:
            doc_id, sec = tok.split("#", 1)
            targets.append((doc_id.strip(), sec.strip() or None))
        else:
            targets.append((tok, None))
    return targets


def _target_matches(
    target_doc: str,
    target_sec: str | None,
    candidate_doc: str,
    candidate_sec: str,
) -> bool:
    if candidate_doc != target_doc:
        return False
    if target_sec is None:
        return True
    return candidate_sec == target_sec


def _norm_value_key(rule: RuleRecord) -> tuple[str, str]:
    """Normalize (operator, value) to detect substantive agreement vs disagreement."""
    val = rule.value.strip().lower()
    try:
        # Treat '10' and '10.0' as identical numeric values
        num = float(val)
        val = f"{num:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        pass
    return (rule.operator.strip(), val)


def _infer_clause_page(doc_id: str, section: str) -> int:
    """Map known multi-page Veridian clauses to their exact PDF page when not stored in rule_registry."""
    if doc_id == "RET-POL-2024":
        if section in {"4", "4.1", "4.2", "5", "5.1", "5.2", "6"}:
            return 3
        if section in {"3.4", "3.5"}:
            return 2
        return 1
    if doc_id == "WAR-POL-2024":
        if section in {"4"}:
            return 2
        return 1
    return 1


def fetch_rules_for_parameter(
    parameter: str,
    db_path: Path | str | None = None,
) -> list[RuleRecord]:
    """Load all rules for `parameter` from SQLite joined with `sources`."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                r.rule_id, r.description, r.parameter, r.operator, r.value,
                r.scope_categories, r.scope_tiers, r.effective_from, r.effective_to,
                r.source_doc_id, r.source_section,
                s.title, s.authority_level, s.version, s.supersedes, s.doc_type
            FROM rule_registry r
            JOIN sources s ON r.source_doc_id = s.doc_id
            WHERE r.parameter = ?
            ORDER BY r.rule_id
            """,
            (parameter,),
        ).fetchall()

    return [
        RuleRecord(
            rule_id=str(row["rule_id"]),
            description=str(row["description"]),
            parameter=str(row["parameter"]),
            operator=str(row["operator"]),
            value=str(row["value"]),
            scope_categories=str(row["scope_categories"]),
            scope_tiers=str(row["scope_tiers"]),
            effective_from=str(row["effective_from"]),
            effective_to=str(row["effective_to"]) if row["effective_to"] else None,
            source_doc_id=str(row["source_doc_id"]),
            source_section=str(row["source_section"]),
            title=str(row["title"]),
            authority_level=int(row["authority_level"]),
            version=str(row["version"]),
            supersedes=str(row["supersedes"]) if row["supersedes"] else None,
            doc_type=str(row["doc_type"]),
            page=_infer_clause_page(str(row["source_doc_id"]), str(row["source_section"])),
        )
        for row in rows
    ]


def resolve_rules(
    candidates: list[RuleRecord],
    parameter: str,
    as_of_date: str,
    category: str | None = None,
    tier: str | None = None,
) -> PrecedenceResult:
    """Apply the exact 5-step Annex A Precedence Policy to a list of RuleRecords."""
    as_of = date.fromisoformat(as_of_date)

    decisions: list[str] = []
    conflicts: list[dict[str, Any]] = []
    active: list[RuleRecord] = []
    upcoming: list[RuleRecord] = []
    expired: list[RuleRecord] = []
    informational: list[RuleRecord] = []

    # ------------------------------------------------------------------
    # STEP 1: Applicability (scope + Level 5 exclusion + effective dates)
    # ------------------------------------------------------------------
    for rule in candidates:
        if not _scope_matches(rule.scope_categories, category):
            continue
        if not _scope_matches(rule.scope_tiers, tier):
            continue

        if rule.authority_level == 5:
            informational.append(rule)
            decisions.append(
                f"Isolated {rule.source_doc_id}#{rule.source_section} (authority level 5, informational only; cannot override) (step 1)"
            )
            continue

        eff_from = date.fromisoformat(rule.effective_from)
        eff_to = date.fromisoformat(rule.effective_to) if rule.effective_to else None

        if eff_from > as_of:
            upcoming.append(rule)
            decisions.append(
                f"Excluded {rule.source_doc_id}#{rule.source_section} as not yet effective on {as_of_date} (effective_from={rule.effective_from}) (step 1)"
            )
            continue

        if eff_to is not None and eff_to < as_of:
            expired.append(rule)
            decisions.append(
                f"Excluded {rule.source_doc_id}#{rule.source_section} as expired on {as_of_date} (effective_to={rule.effective_to}) (step 1)"
            )
            continue

        active.append(rule)

    if not active:
        return PrecedenceResult(
            parameter=parameter,
            as_of_date=as_of_date,
            status="NOT_FOUND",
            upcoming=upcoming,
            expired=expired,
            informational=informational,
            decisions=decisions,
            conflicts_detected=conflicts,
        )

    # ------------------------------------------------------------------
    # STEP 2: Explicit supersession (Authority Level 1 or 2 ONLY; supports chains)
    # ------------------------------------------------------------------
    superseded_ids: set[str] = set()
    superseded_by_map: dict[str, list[RuleRecord]] = {}

    for rule in active:
        targets = _parse_supersedes_targets(rule.supersedes)
        if not targets:
            continue
        if rule.authority_level not in (1, 2):
            decisions.append(
                f"Ignored supersession claim by {rule.source_doc_id}#{rule.source_section} "
                f"(authority level {rule.authority_level} cannot supersede; only level 1 or 2 may supersede) (step 2)"
            )
            continue

        for other in active:
            if other.rule_id == rule.rule_id:
                continue
            if any(
                _target_matches(t_doc, t_sec, other.source_doc_id, other.source_section)
                for t_doc, t_sec in targets
            ):
                superseded_ids.add(other.rule_id)
                superseded_by_map.setdefault(other.rule_id, []).append(rule)
                decisions.append(
                    f"{rule.source_doc_id}#{rule.source_section} supersedes "
                    f"{other.source_doc_id}#{other.source_section} (step 2)"
                )

    remaining = [r for r in active if r.rule_id not in superseded_ids]
    if not remaining:
        # Mutual/cyclic supersession -> cannot resolve; send full active set to Step 5
        decisions.append(
            "Mutual or cyclic supersession detected among active rules; escalating to unresolved conflict (step 2)"
        )
        remaining = list(active)
    else:
        for loser in active:
            if loser.rule_id in superseded_ids:
                winners = superseded_by_map.get(loser.rule_id, [])
                if any(_norm_value_key(w) != _norm_value_key(loser) for w in winners):
                    final_winner = next((w for w in winners if w.rule_id not in superseded_ids), winners[0])
                    conflicts.append(
                        {
                            "parameter": parameter,
                            "winner": final_winner.rule_id,
                            "winner_source": f"{final_winner.source_doc_id}#{final_winner.source_section}",
                            "overridden": loser.rule_id,
                            "overridden_source": f"{loser.source_doc_id}#{loser.source_section}",
                            "resolution": [
                                f"superseded by {final_winner.source_doc_id}#{final_winner.source_section} (step 2)"
                            ],
                            "unresolved": False,
                        }
                    )

    # ------------------------------------------------------------------
    # STEP 3: Authority (lower numeric authority_level wins regardless of date)
    # ------------------------------------------------------------------
    if len(remaining) > 1:
        best_auth = min(r.authority_level for r in remaining)
        winners_s3 = [r for r in remaining if r.authority_level == best_auth]
        losers_s3 = [r for r in remaining if r.authority_level > best_auth]
        if losers_s3:
            w_label = ", ".join(f"{w.source_doc_id}#{w.source_section}" for w in winners_s3)
            for loser in losers_s3:
                decisions.append(
                    f"{w_label} (authority level {best_auth}) prevails over "
                    f"{loser.source_doc_id}#{loser.source_section} (authority level {loser.authority_level}) (step 3)"
                )
                if any(_norm_value_key(w) != _norm_value_key(loser) for w in winners_s3):
                    conflicts.append(
                        {
                            "parameter": parameter,
                            "winner": winners_s3[0].rule_id,
                            "winner_source": f"{winners_s3[0].source_doc_id}#{winners_s3[0].source_section}",
                            "overridden": loser.rule_id,
                            "overridden_source": f"{loser.source_doc_id}#{loser.source_section}",
                            "resolution": [
                                f"higher authority level {best_auth} prevails over level {loser.authority_level} (step 3)"
                            ],
                            "unresolved": False,
                        }
                    )
        remaining = winners_s3

    # ------------------------------------------------------------------
    # STEP 4: Recency (within the SAME authority level, later effective_from wins)
    # ------------------------------------------------------------------
    if len(remaining) > 1:
        latest_date = max(date.fromisoformat(r.effective_from) for r in remaining)
        winners_s4 = [r for r in remaining if date.fromisoformat(r.effective_from) == latest_date]
        losers_s4 = [r for r in remaining if date.fromisoformat(r.effective_from) < latest_date]
        if losers_s4:
            w_label = ", ".join(f"{w.source_doc_id}#{w.source_section}" for w in winners_s4)
            for loser in losers_s4:
                decisions.append(
                    f"{w_label} (effective_from {latest_date.isoformat()}) prevails over "
                    f"{loser.source_doc_id}#{loser.source_section} (effective_from {loser.effective_from}) (step 4)"
                )
                if any(_norm_value_key(w) != _norm_value_key(loser) for w in winners_s4):
                    conflicts.append(
                        {
                            "parameter": parameter,
                            "winner": winners_s4[0].rule_id,
                            "winner_source": f"{winners_s4[0].source_doc_id}#{winners_s4[0].source_section}",
                            "overridden": loser.rule_id,
                            "overridden_source": f"{loser.source_doc_id}#{loser.source_section}",
                            "resolution": [
                                f"later effective_from {latest_date.isoformat()} prevails over {loser.effective_from} within authority level {winners_s4[0].authority_level} (step 4)"
                            ],
                            "unresolved": False,
                        }
                    )
        remaining = winners_s4

    # ------------------------------------------------------------------
    # STEP 5: Unresolved Conflict Check (ZERO hidden tie-breakers!)
    # ------------------------------------------------------------------
    distinct_values = {_norm_value_key(r) for r in remaining}
    if len(distinct_values) > 1:
        competing_sorted = sorted(
            remaining, key=lambda r: (r.source_doc_id, r.source_section, r.rule_id)
        )
        competing_desc = " vs ".join(
            f"{r.source_doc_id}#{r.source_section} ({r.operator} {r.value})"
            for r in competing_sorted
        )
        decisions.append(f"Unresolved conflict: {competing_desc} (step 5)")
        conflicts.append(
            {
                "parameter": parameter,
                "winner": None,
                "competing_rules": [
                    {
                        "rule_id": r.rule_id,
                        "source": f"{r.source_doc_id}#{r.source_section}",
                        "value": _coerce_display_value(r.value),
                        "authority_level": r.authority_level,
                        "effective_from": r.effective_from,
                    }
                    for r in competing_sorted
                ],
                "resolution": ["unresolved conflict (step 5); both sources cited"],
                "unresolved": True,
                "advice": CONFLICT_ADVICE,
            }
        )
        return PrecedenceResult(
            parameter=parameter,
            as_of_date=as_of_date,
            status="CONFLICT_FLAGGED",
            winner=None,
            competing=competing_sorted,
            upcoming=upcoming,
            expired=expired,
            informational=informational,
            decisions=decisions,
            conflicts_detected=conflicts,
            advice=CONFLICT_ADVICE,
        )

    winner = sorted(remaining, key=lambda r: r.rule_id)[0]
    return PrecedenceResult(
        parameter=parameter,
        as_of_date=as_of_date,
        status="RESOLVED",
        winner=winner,
        competing=[],
        upcoming=upcoming,
        expired=expired,
        informational=informational,
        decisions=decisions,
        conflicts_detected=conflicts,
    )


def resolve_rule_from_db(
    parameter: str,
    as_of_date: str,
    category: str | None = None,
    tier: str | None = None,
    db_path: Path | str | None = None,
) -> PrecedenceResult:
    """Fetch `parameter` rules from SQLite `rule_registry` and apply Annex A Steps 1–5."""
    candidates = fetch_rules_for_parameter(parameter, db_path=db_path)
    return resolve_rules(
        candidates=candidates,
        parameter=parameter,
        as_of_date=as_of_date,
        category=category,
        tier=tier,
    )


def fetch_upcoming_sources(
    as_of_date: str,
    category: str | None = None,
    tier: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return Level 1–4 documents from `sources` not yet effective on `as_of_date`."""
    as_of = date.fromisoformat(as_of_date)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM sources WHERE authority_level <= 4 ORDER BY effective_from ASC"
        ).fetchall()

    upcoming: list[dict[str, Any]] = []
    for row in rows:
        if date.fromisoformat(str(row["effective_from"])) <= as_of:
            continue
        if not _scope_matches(str(row["scope_categories"]), category):
            continue
        if not _scope_matches(str(row["scope_tiers"]), tier):
            continue
        upcoming.append(dict(row))
    return upcoming


def resolve_document_chunks(
    chunks: list[RetrievedChunk],
    as_of_date: str,
    category: str | None = None,
    tier: str | None = None,
    db_path: Path | str | None = None,
) -> ChunkPrecedenceResult:
    """Apply Annex A Steps 1–4 filtering & ordering to retrieved RAG chunks using live SQLite `sources`."""
    as_of = date.fromisoformat(as_of_date)

    # Load authoritative source metadata from SQLite so live updates are always respected
    sources_map: dict[str, dict[str, Any]] = {}
    with get_connection(db_path) as conn:
        for row in conn.execute("SELECT * FROM sources").fetchall():
            sources_map[str(row["doc_id"])] = dict(row)

    active: list[RetrievedChunk] = []
    superseded: list[RetrievedChunk] = []
    upcoming: list[RetrievedChunk] = []
    expired: list[RetrievedChunk] = []
    informational: list[RetrievedChunk] = []
    decisions: list[str] = []
    conflicts: list[dict[str, Any]] = []

    # Step 1: Applicability & Level 5 isolation
    for ch in chunks:
        src = sources_map.get(ch.doc_id)
        auth_lvl = int(src["authority_level"]) if src else int(ch.metadata.get("authority_level", 5))
        eff_from_str = str(src["effective_from"]) if src else str(ch.metadata.get("effective_from", "1970-01-01"))
        eff_to_str = str(src["effective_to"]) if (src and src.get("effective_to")) else str(ch.metadata.get("effective_to") or "")
        scope_cats = str(src["scope_categories"]) if src else str(ch.metadata.get("scope_categories", "ALL"))
        scope_tiers = str(src["scope_tiers"]) if src else str(ch.metadata.get("scope_tiers", "ALL"))

        if auth_lvl == 5:
            informational.append(ch)
            decisions.append(
                f"Isolated chunk {ch.doc_id}#{ch.section} (authority level 5, informational only) (step 1)"
            )
            continue

        if category and not _scope_matches(scope_cats, category):
            continue
        if tier and not _scope_matches(scope_tiers, tier):
            continue

        eff_from = date.fromisoformat(eff_from_str)
        eff_to = date.fromisoformat(eff_to_str) if eff_to_str else None
        if eff_from > as_of:
            upcoming.append(ch)
            decisions.append(
                f"Excluded chunk {ch.doc_id}#{ch.section} as upcoming (effective_from={eff_from_str} > {as_of_date}) (step 1)"
            )
            continue
        if eff_to is not None and eff_to < as_of:
            expired.append(ch)
            decisions.append(
                f"Excluded chunk {ch.doc_id}#{ch.section} as expired (effective_to={eff_to_str} < {as_of_date}) (step 1)"
            )
            continue

        active.append(ch)

    # Step 2: Explicit supersession (Level 1 or 2 ONLY) across active chunks
    superseded_chunk_ids: set[str] = set()
    for ch in active:
        src = sources_map.get(ch.doc_id)
        auth_lvl = int(src["authority_level"]) if src else int(ch.metadata.get("authority_level", 5))
        sup_raw = str(src["supersedes"]) if (src and src.get("supersedes")) else str(ch.metadata.get("supersedes") or "")
        targets = _parse_supersedes_targets(sup_raw)
        if not targets:
            continue
        if auth_lvl not in (1, 2):
            decisions.append(
                f"Ignored supersession claim on chunk {ch.doc_id}#{ch.section} (authority level {auth_lvl}) (step 2)"
            )
            continue
        for other in active:
            if other.chunk_id == ch.chunk_id or other.doc_id == ch.doc_id:
                continue
            if any(_target_matches(td, ts, other.doc_id, other.section) for td, ts in targets):
                if other.chunk_id not in superseded_chunk_ids:
                    superseded_chunk_ids.add(other.chunk_id)
                    decisions.append(
                        f"{ch.doc_id}#{ch.section} supersedes {other.doc_id}#{other.section} (step 2)"
                    )
                    conflicts.append(
                        {
                            "parameter": "document_clause",
                            "winner_source": f"{ch.doc_id}#{ch.section}",
                            "overridden_source": f"{other.doc_id}#{other.section}",
                            "resolution": [f"superseded by {ch.doc_id}#{ch.section} (step 2)"],
                            "unresolved": False,
                        }
                    )

    surviving: list[RetrievedChunk] = []
    for ch in active:
        if ch.chunk_id in superseded_chunk_ids:
            superseded.append(ch)
        else:
            surviving.append(ch)

    # Steps 3 & 4: Sort surviving chunks prioritizing higher authority (lower number),
    # then later effective_from, then retrieval score
    def _sort_key(ch: RetrievedChunk) -> tuple[int, int, float]:
        src = sources_map.get(ch.doc_id)
        auth_lvl = int(src["authority_level"]) if src else int(ch.metadata.get("authority_level", 5))
        eff_str = str(src["effective_from"]) if src else str(ch.metadata.get("effective_from", "1970-01-01"))
        eff_ord = date.fromisoformat(eff_str).toordinal()
        return (auth_lvl, -eff_ord, -ch.score)

    surviving.sort(key=_sort_key)

    return ChunkPrecedenceResult(
        as_of_date=as_of_date,
        active_chunks=surviving,
        superseded_chunks=superseded,
        upcoming_chunks=upcoming,
        expired_chunks=expired,
        informational_chunks=informational,
        decisions=decisions,
        conflicts_detected=conflicts,
    )
