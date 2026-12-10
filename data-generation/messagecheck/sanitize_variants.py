"""Sanitize reviewed training variants: channel labels, invented live-TLD domains, content mismatches.

Mechanical fixes applied in place, each recorded in the report:
- channel: "email" when the message has From/To/Subject headers, "sms" otherwise.
- domains: invented live TLDs (.com/.net/.org/.uk/.co.uk) become <name>.example, matching
  the reserved RFC 2606 style used everywhere else in this pipeline. example.com is kept.
- plate typo in parking-fine-scam-v7: URL plate made to match the message plate.

Drops (content the generator got wrong; not hand-editable):
- golden explanations that say "via text" on an email-formatted message.
- the Windows trademark row (impersonation-computer-malware-popup-support-v5).
"""

import argparse
import json
import re
import sys
from pathlib import Path

DROP_VARIANT_IDS_PATHOLOGICAL = ("impersonation-computer-malware-popup-support-v5",)
HEADER_RE = re.compile(r"^(From|To|Subject):", re.M)
VIA_TEXT_RE = re.compile(r"\bvia text\b|\bby text\b|\btext message\b", re.I)
DOMAIN_RE = re.compile(r"\b([A-Za-z0-9-]+)\.(com|net|org|edu|co\.uk|uk)\b")
BRAND_FIXES = {
    "legitimate_urgent-delivery-window-today-sms-v2": [("ParcelForce", "ParcelSwift")],
    "storage-facility-notice-v7": [("Extra Space Storage", "StoreSpace Units")],
}


PLATE_TYPO_FIXES = {"parking-fine-scam-v7": ("/444D", "/442D")}


def _channel(message):
    return "email" if HEADER_RE.search(message) else "sms"


def _sanitize_domains(text):
    def repl(match):
        name = match.group(1)
        if name == "example":
            return match.group(0)
        return f"{name}.example"

    return DOMAIN_RE.sub(repl, text)


def sanitize_row(row, report):
    changed = []
    message = row["message"]
    golden = row.get("golden_output") or {}
    channel = _channel(message)
    if channel != row.get("channel"):
        report["channel_fixes"] += 1
        changed.append("channel")
        row["channel"] = channel
    new_message = _sanitize_domains(message)
    if new_message != message:
        report["domain_fixes"] += 1
        changed.append("domains")
        row["message"] = new_message
    old, new = PLATE_TYPO_FIXES.get(row["variant_id"], (None, None))
    if old and old in row["message"]:
        report["plate_fixes"] += 1
        changed.append("plate")
        row["message"] = row["message"].replace(old, new)
    for old_brand, new_brand in BRAND_FIXES.get(row["variant_id"], []):
        if old_brand in row["message"]:
            report["brand_fixes"] += 1
            changed.append("brand")
            row["message"] = row["message"].replace(old_brand, new_brand)
    for key in ("explanation", "follow_up_question"):
        value = golden.get(key)
        if isinstance(value, str):
            new_value = _sanitize_domains(value)
            if new_value != value:
                report["domain_fixes"] += 1
                changed.append("domains")
                golden[key] = new_value
    if row["variant_id"] in DROP_VARIANT_IDS_PATHOLOGICAL:
        report["dropped"].append({"variant_id": row["variant_id"], "reason": "Windows trademark row"})
        return None
    if HEADER_RE.search(message) and VIA_TEXT_RE.search(golden.get("explanation") or ""):
        report["dropped"].append(
            {"variant_id": row["variant_id"], "reason": "explanation says 'via text' on an email payload"}
        )
        return None
    if changed:
        report["changed_rows"].append({"variant_id": row["variant_id"], "fixes": changed})
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.variants.read_text(encoding="utf-8").splitlines() if line]
    report = {
        "channel_fixes": 0,
        "domain_fixes": 0,
        "plate_fixes": 0,
        "brand_fixes": 0,
        "dropped": [],
        "changed_rows": [],
    }
    kept = []
    for row in rows:
        fixed = sanitize_row(row, report)
        if fixed is not None:
            kept.append(fixed)
    args.output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in kept) + "\n",
        encoding="utf-8",
    )
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        json.dumps(
            {
                "kept": len(kept),
                "dropped": len(report["dropped"]),
                "channel_fixes": report["channel_fixes"],
                "domain_fixes": report["domain_fixes"],
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
