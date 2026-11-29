from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

DATE_PATTERNS = (
    re.compile(r"\b(?P<year>20\d{2})[-/.](?P<month>0?[1-9]|1[0-2])[-/.](?P<day>0?[1-9]|[12]\d|3[01])\b"),
    re.compile(r"\b(?P<day>0?[1-9]|[12]\d|3[01])[-/.](?P<month>0?[1-9]|1[0-2])[-/.](?P<year>20\d{2})\b"),
)
AMOUNT_PATTERN = re.compile(
    r"(?:(?P<prefix>MAD|DHS?|DIRHAMS?|EUR|USD|\$|€|%)\s*)?"
    r"(?P<amount>\d{1,3}(?:[\s\u00a0.]\d{3})+(?:[, .]\d{1,2})?|\d+(?:[,.]\d{1,2})?)"
    r"\s*(?P<suffix>MAD|DHS?|DIRHAMS?|EUR|USD|\$|€|%)?",
    re.IGNORECASE,
)
REFERENCE_PATTERNS = (
    re.compile(r"\b(?:SIN|POL|REF|DOSSIER)[-/# ]?[A-Z0-9][A-Z0-9/-]{3,}\b", re.IGNORECASE),
    re.compile(r"\b(?:r[eé]f(?:[eé]rence)?|n[°o])\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{3,})\b", re.IGNORECASE),
)


def analyze_description(text: str, declared_accident_date: datetime | date | None = None) -> dict[str, Any]:
    """Transparent extraction rules; this intentionally makes no ML claims."""
    normalized = " ".join(text.split())
    dates: list[str] = []
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(normalized):
            values = {key: int(value) for key, value in match.groupdict().items()}
            try:
                value = date(values["year"], values["month"], values["day"]).isoformat()
            except ValueError:
                continue
            if value not in dates:
                dates.append(value)
    mentions = []
    for label, pattern in (("collision", r"collision|choc|percut"), ("glass", r"vitre|pare-brise|glace"),
                           ("fire", r"incendie|feu|br[uû]l"), ("theft", r"vol|d[eé]rob"),
                           ("injury", r"bless|victime|hospitalis")):
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            mentions.append(label)
    amounts = []
    for match in AMOUNT_PATTERN.finditer(normalized):
        currency = (match.group("suffix") or match.group("prefix") or "").upper()
        if not currency:
            continue
        raw_amount = re.sub(r"[\s\u00a0]", "", match.group("amount"))
        if "," in raw_amount:
            raw_amount = raw_amount.replace(".", "").replace(",", ".")
        elif raw_amount.count(".") > 1:
            raw_amount = raw_amount.replace(".", "")
        try:
            value = float(raw_amount)
        except ValueError:
            continue
        item = {"value": value, "currency": currency}
        if item not in amounts:
            amounts.append(item)
    references = []
    for pattern in REFERENCE_PATTERNS:
        for match in pattern.finditer(normalized):
            value = (match.group(1) if match.lastindex else match.group(0)).upper()
            if value not in references:
                references.append(value)
    inconsistencies = []
    if len(dates) > 1:
        inconsistencies.append({"type": "multiple_dates", "values": dates,
                                "message": "Plusieurs dates distinctes apparaissent dans la déclaration; vérification humaine requise."})
    if declared_accident_date and dates:
        declared = declared_accident_date.date() if isinstance(declared_accident_date, datetime) else declared_accident_date
        declared_text = declared.isoformat()
        if declared_text not in dates:
            inconsistencies.append({"type": "declared_date_mismatch", "declared": declared_text, "mentioned": dates,
                                    "message": "La date structurée diffère des dates extraites par règle; vérifier la déclaration."})
    return {
        "method": "transparent_regex_rules_v1",
        "text_length": len(normalized),
        "dates": dates,
        "event_mentions": mentions,
        "amounts": amounts,
        "references": references,
        "inconsistencies": inconsistencies,
        "limitations": "Extraction de règles explicites; ne comprend pas la causalité et ne détermine pas la responsabilité.",
    }
