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
    re.compile(r"\b(?:SIN|CTR|FAC|POL|REF|DOSSIER)(?:[-/#]+\s*|\s+|(?=\d))[A-Z0-9][A-Z0-9/-]{3,}\b", re.IGNORECASE),
    re.compile(r"\b(?:r[eé]f(?:[eé]rence)?|n[°o])\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{3,})\b", re.IGNORECASE),
)
INVOICE_DATE_TERMS = re.compile(r"\b(?:facture|facturation|factur[eé]e?|invoice|[eé]mission|[eé]mis[e]?)\b", re.IGNORECASE)
ACCIDENT_DATE_TERMS = re.compile(
    r"\b(?:accident|sinistre|collision|choc|survenu|survenance|incident|d[eé]clar[eé]e?|d[eé]claration)\b",
    re.IGNORECASE,
)


def analyze_description(text: str, declared_accident_date: datetime | date | None = None) -> dict[str, Any]:
    """Transparent extraction rules; this intentionally makes no ML claims."""
    normalized = " ".join(text.split())
    dates: list[str] = []
    date_mentions: list[dict[str, str]] = []
    # Split on sentence punctuation followed by whitespace, so dots inside
    # dates such as 03.02.2026 are not treated as sentence boundaries.
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            values = {key: int(value) for key, value in match.groupdict().items()}
            try:
                value = date(values["year"], values["month"], values["day"]).isoformat()
            except ValueError:
                continue
            if value not in dates:
                dates.append(value)
            sentence = next((part for part in sentences if part in text and
                             text.find(part) <= match.start() < text.find(part) + len(part)), "")
            sentence_start = text.find(sentence) if sentence else 0
            sentence_end = sentence_start + len(sentence)
            context_start = max(sentence_start, match.start() - 80)
            context_end = min(sentence_end, match.end() + 80)
            context = text[context_start:context_end]
            relative_date = match.start() - context_start
            keyword_matches = []
            for keyword_type, keyword_pattern in (("invoice", INVOICE_DATE_TERMS), ("accident", ACCIDENT_DATE_TERMS)):
                keyword_matches.extend((abs(found.start() - relative_date), keyword_type)
                                       for found in keyword_pattern.finditer(context))
            if keyword_matches:
                nearest_distance = min(distance for distance, _ in keyword_matches)
                nearest_types = {kind for distance, kind in keyword_matches if distance == nearest_distance}
                kind = next(iter(nearest_types)) if len(nearest_types) == 1 else "other"
            elif ACCIDENT_DATE_TERMS.search(sentence) and (len(DATE_PATTERNS[0].findall(sentence)) + len(DATE_PATTERNS[1].findall(sentence)) > 1):
                kind = "accident"
            else:
                kind = "other"
            mention = {"date": value, "type": kind}
            if mention not in date_mentions:
                date_mentions.append(mention)
    accident_dates = list(dict.fromkeys(item["date"] for item in date_mentions if item["type"] == "accident"))
    invoice_dates = list(dict.fromkeys(item["date"] for item in date_mentions if item["type"] == "invoice"))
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
            if value in {"SINISTRE", "SINISTRES"}:
                continue
            if value not in references:
                references.append(value)
    inconsistencies = []
    if len(accident_dates) > 1:
        inconsistencies.append({"type": "multiple_dates", "values": accident_dates,
                                "message": "Plusieurs dates distinctes apparaissent dans la déclaration; vérification humaine requise."})
    if declared_accident_date and accident_dates:
        declared = declared_accident_date.date() if isinstance(declared_accident_date, datetime) else declared_accident_date
        declared_text = declared.isoformat()
        if declared_text not in accident_dates:
            inconsistencies.append({"type": "declared_date_mismatch", "declared": declared_text, "mentioned": accident_dates,
                                    "message": "La date structurée diffère des dates extraites par règle; vérifier la déclaration."})
    return {
        "method": "transparent_regex_rules_v1",
        "text_length": len(normalized),
        "dates": dates,
        "date_mentions": date_mentions,
        "accident_dates": accident_dates,
        "invoice_dates": invoice_dates,
        "event_mentions": mentions,
        "amounts": amounts,
        "references": references,
        "inconsistencies": inconsistencies,
        "limitations": "Extraction de règles explicites; ne comprend pas la causalité et ne détermine pas la responsabilité.",
    }
