from __future__ import annotations

import json
from typing import Any


CAF_FIELDS = [
    "case_type",
    "parties_roles",
    "legal_relations",
    "core_facts",
    "dispute_issues",
    "remedy_goals",
    "procedural_stage",
    "contract_or_condition_clauses",
    "exception_signals",
    "missing_facts",
]

CAF_LIST_FIELDS = {
    "parties_roles",
    "legal_relations",
    "core_facts",
    "dispute_issues",
    "remedy_goals",
    "contract_or_condition_clauses",
    "exception_signals",
    "missing_facts",
}

AAF_FIELDS = [
    "article_id",
    "law_domain",
    "target_subject",
    "governed_relations",
    "prerequisites",
    "exceptions",
    "procedural_scope",
    "legal_effects",
    "issue_tags",
    "evidence_cues",
]

AAF_LIST_FIELDS = {
    "target_subject",
    "governed_relations",
    "prerequisites",
    "exceptions",
    "procedural_scope",
    "legal_effects",
    "issue_tags",
    "evidence_cues",
}

VALID_PROCEDURAL_STAGES = {
    "咨询初期",
    "合同订立前",
    "合同履行中",
    "违约争议中",
    "维权准备",
    "诉前",
    "诉讼中",
    "执行阶段",
    "未知",
}

VALID_AAF_SCOPES = (VALID_PROCEDURAL_STAGES - {"未知"}) | {"一般阶段"}

AAF_SCOPE_MAP = {
    "侦查": "诉讼中",
    "侦查阶段": "诉讼中",
    "侦查期间": "诉讼中",
    "审查逮捕阶段": "诉讼中",
    "审查起诉": "诉讼中",
    "审查起诉阶段": "诉讼中",
    "审查起诉期间": "诉讼中",
    "审判": "诉讼中",
}

AAF_LAW_DOMAIN_MAP = {"税收": "税法"}


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return [str(item).strip() for item in values if str(item).strip()]


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def normalize_caf(frame: dict[str, Any], fallback_case_type: str = "") -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for field in CAF_FIELDS:
        if field in CAF_LIST_FIELDS:
            normalized[field] = _as_list(frame.get(field))
        else:
            normalized[field] = str(frame.get(field, "") or "").strip()
    if not normalized["case_type"]:
        normalized["case_type"] = fallback_case_type.strip()
    if normalized["procedural_stage"] not in VALID_PROCEDURAL_STAGES:
        normalized["procedural_stage"] = "未知"
    return normalized


def normalize_aaf(frame: dict[str, Any], article_name: str = "") -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for field in AAF_FIELDS:
        if field in AAF_LIST_FIELDS:
            normalized[field] = _unique(_as_list(frame.get(field)))
        else:
            normalized[field] = str(frame.get(field, "") or "").strip()
    normalized["article_id"] = article_name.strip() or normalized["article_id"]
    if not normalized["law_domain"]:
        normalized["law_domain"] = "未知"
    normalized["law_domain"] = AAF_LAW_DOMAIN_MAP.get(
        normalized["law_domain"], normalized["law_domain"]
    )
    normalized["procedural_scope"] = _unique(
        [
            mapped if mapped in VALID_AAF_SCOPES else "一般阶段"
            for value in normalized["procedural_scope"]
            for mapped in [AAF_SCOPE_MAP.get(value, value)]
        ]
    )
    return normalized


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "；".join(str(item).strip() for item in value if str(item).strip())
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _linearize(frame: dict[str, Any], fields: list[tuple[str, str]]) -> str:
    lines = []
    for label, key in fields:
        text = _to_text(frame.get(key))
        if text:
            lines.append(f"{label}: {text}")
    return "\n".join(lines)


def linearize_caf(row: dict[str, Any]) -> str:
    caf = row.get("caf", row)
    return _linearize(
        caf,
        [
            ("Case type", "case_type"),
            ("Dispute issues", "dispute_issues"),
            ("Core facts", "core_facts"),
            ("Legal relations", "legal_relations"),
            ("Party roles", "parties_roles"),
            ("Remedy goals", "remedy_goals"),
            ("Missing facts", "missing_facts"),
            ("Procedural stage", "procedural_stage"),
        ],
    )


def linearize_aaf(row: dict[str, Any]) -> str:
    aaf = row.get("aaf", row)
    target_subject = aaf.get("target_subject", aaf.get("target_subjects", []))
    if "target_subject" not in aaf:
        aaf = dict(aaf)
        aaf["target_subject"] = target_subject
    return _linearize(
        aaf,
        [
            ("Issue tags", "issue_tags"),
            ("Prerequisites", "prerequisites"),
            ("Legal effects", "legal_effects"),
            ("Evidence cues", "evidence_cues"),
            ("Target subjects", "target_subject"),
            ("Governed relations", "governed_relations"),
            ("Procedural scope", "procedural_scope"),
        ],
    )


def raw_query_text(row: dict[str, Any], include_history: bool = False) -> str:
    query = str(row.get("query", "") or "").strip()
    if not include_history:
        return query
    history = [str(item).strip() for item in row.get("history_queries", []) if str(item).strip()]
    return "\n".join(history + [query]) if history else query


def raw_document_text(row: dict[str, Any]) -> str:
    name = str(row.get("name", "") or "").strip()
    content = str(row.get("content", "") or "").strip()
    return "\n".join(part for part in (name, content) if part)


def document_id(row: dict[str, Any], prefer_name: bool = False) -> str:
    if prefer_name and str(row.get("name", "") or "").strip():
        return str(row["name"]).strip()
    if str(row.get("docid", "") or "").strip():
        return str(row["docid"]).strip()
    if str(row.get("id", "") or "").strip():
        return str(row["id"]).strip()
    return str(row.get("name", "") or "").strip()
