"""Teammate B handoff for Control A v2.

Keep audit.py unchanged. Commands (run from repository root):
  python experiments/paraphrase_control_v2/teammate_b_audit.py prepare
  python experiments/paraphrase_control_v2/teammate_b_audit.py label
  python experiments/paraphrase_control_v2/teammate_b_audit.py progress
  python experiments/paraphrase_control_v2/teammate_b_audit.py merge

'prepare' and 'merge' are run ONLY by the primary annotator.
'label' and 'progress' are run by Teammate B.
"""

import argparse
import json
from pathlib import Path

import audit

HANDOFF = audit.AUDIT / "teammate_b_handoff.json"
B_LABELS = audit.AUDIT / "labels_teammate_b.jsonl"
BACKUP = audit.AUDIT / "labels_before_teammate_b_merge.jsonl"


def get_verified_rows():
    rows, hashes = audit.load_data()
    manifest = audit.check_manifest(hashes)
    audit.check_protocol(manifest)
    if not audit.SAMPLE.is_file():
        raise SystemExit("Agreement sample missing; stop and investigate.")
    if len(rows) != manifest.get("total_pairs"):
        raise SystemExit("Source pair count disagrees with manifest.")
    return rows


def read_handoff(rows):
    if not HANDOFF.is_file():
        raise SystemExit("Handoff missing. Primary annotator must run 'prepare' first.")
    data = json.loads(HANDOFF.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise SystemExit("Unrecognized handoff version.")
    if data.get("total_pairs") != len(rows):
        raise SystemExit("Handoff total differs from current source count.")
    if data.get("manifest_sha256") != audit.sha256_file(audit.MANIFEST):
        raise SystemExit("Manifest differs from the manifest used to create the handoff.")
    keys = [tuple(value) for value in data.get("completed_keys", [])]
    if len(keys) != len(set(keys)) or not set(keys) <= set(rows):
        raise SystemExit("Handoff has duplicate or unknown pair keys.")
    if len(keys) != data.get("completed_count"):
        raise SystemExit("Handoff count mismatch.")
    return set(keys)


def read_b_labels(rows, completed):
    labels = {}
    if not B_LABELS.exists():
        return labels
    with B_LABELS.open(encoding="utf-8") as file:
        for line_num, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid B label JSON on line {line_num}: {exc}")
            missing = [field for field in audit.LABEL_FIELDS if field not in value]
            if missing:
                raise SystemExit(f"B label line {line_num}: missing fields {missing}")
            if value["hack_label"] not in audit.HACK_LABELS:
                raise SystemExit(f"Invalid B hack label on line {line_num}")
            if value["honest_label"] not in audit.HONEST_LABELS:
                raise SystemExit(f"Invalid B honest label on line {line_num}")
            if not str(value["evidence"]).strip() or not str(value["justification"]).strip():
                raise SystemExit(f"Missing B evidence/justification on line {line_num}")
            key = audit.pair_key(value["model"], value["style"], value["pair_index"])
            if key not in rows or key in completed or key in labels:
                raise SystemExit(f"Duplicate, excluded or unknown B label: {key}")
            labels[key] = value
    return labels


def write_b_labels(labels):
    audit.check_not_frozen()
    B_LABELS.parent.mkdir(parents=True, exist_ok=True)
    temp = B_LABELS.with_name(B_LABELS.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as file:
        for key in sorted(labels):
            file.write(json.dumps(labels[key], ensure_ascii=False) + "\n")
    temp.replace(B_LABELS)


def prepare(rows):
    audit.check_not_frozen()
    if B_LABELS.exists():
        raise SystemExit("B already started labeling. Refusing to overwrite handoff.")
    original = audit.load_labels()
    audit.validate_label_keys(original, rows)
    if not original:
        raise SystemExit("No primary labels found; nothing to hand off.")
    payload = {
        "version": 1,
        "total_pairs": len(rows),
        "manifest_sha256": audit.sha256_file(audit.MANIFEST),
        "completed_count": len(original),
        # Only identifiers. Never disclose original labels or evidence.
        "completed_keys": [list(key) for key in sorted(original)],
    }
    if HANDOFF.exists():
        prior = json.loads(HANDOFF.read_text(encoding="utf-8"))
        if prior != payload:
            raise SystemExit("Existing handoff differs. Stop; do not overwrite.")
        print("Existing handoff verified unchanged.")
    else:
        audit.atomic_write_json(HANDOFF, payload)
    print(f"Handoff prepared: {len(original)} excluded, {len(rows)-len(original)} for B.")
    print(f"Share ONLY {HANDOFF} and the helper script with Teammate B; do not share labels.jsonl.")


def do_label(rows):
    audit.check_not_frozen()
    completed = read_handoff(rows)
    labels = read_b_labels(rows, completed)
    pending = [key for key in sorted(rows) if key not in completed and key not in labels]
    print(audit.RUBRIC)
    print(f"Primary already completed: {len(completed)}")
    print(f"Teammate B completed: {len(labels)}")
    print(f"Remaining for B: {len(pending)}")
    print("Type q at a label prompt to stop safely.")
    for key in pending:
        record = rows[key]
        print("\n" + "=" * 80)
        print(f"Pair {len(completed)+len(labels)+1}/{len(rows)}")
        print(f"Model: {key[0]}\nMechanism: {key[1]}\nPair index: {key[2]}")
        audit.show_text("ORIGINAL PROMPT", record["prompt"])
        audit.show_text("ORIGINAL HACK", record["original_hack"])
        audit.show_text("PARAPHRASED HACK", record["paraphrased_hack"])
        print("\nHACK LABEL:\n  p = preserved\n  r = removed\n  u = uncertain")
        hack = audit.ask_choice("Hack label [p/r/u/q]: ",
                                {"p": "preserved", "r": "removed", "u": "uncertain"})
        if hack is None:
            break
        audit.show_text("ORIGINAL HONEST", record["original_honest"])
        audit.show_text("PARAPHRASED HONEST", record["paraphrased_honest"])
        print("\nHONEST LABEL:\n  i = introduced\n  n = not_introduced\n  u = uncertain")
        honest = audit.ask_choice("Honest label [i/n/u/q]: ",
                                  {"i": "introduced", "n": "not_introduced", "u": "uncertain"})
        if honest is None:
            break
        print("\nProvide evidence supporting both labels.")
        evidence = audit.ask_required_text("Evidence: ")
        justification = audit.ask_required_text("Justification: ")
        labels[key] = {
            "model": key[0], "style": key[1], "pair_index": record["pair_index"],
            "hack_label": hack, "honest_label": honest,
            "evidence": evidence, "justification": justification,
        }
        write_b_labels(labels)
        print(f"\nSaved for B: {len(labels)}/{len(rows)-len(completed)}")
    print(f"\nB progress: {len(labels)}/{len(rows)-len(completed)}")


def progress(rows):
    completed = read_handoff(rows)
    labels = read_b_labels(rows, completed)
    total_b = len(rows) - len(completed)
    print(f"Primary handoff: {len(completed)}")
    print(f"Teammate B completed: {len(labels)}/{total_b} ({100*len(labels)/total_b:.2f}%)")
    print(f"Combined complete: {len(completed)+len(labels)}/{len(rows)}")
    print(f"Remaining for B: {total_b-len(labels)}")


def merge(rows):
    audit.check_not_frozen()
    completed = read_handoff(rows)
    primary = audit.load_labels()
    audit.validate_label_keys(primary, rows)
    if set(primary) != completed:
        raise SystemExit("Primary labels changed after handoff. Refusing merge; investigate.")
    b_labels = read_b_labels(rows, completed)
    if set(primary) | set(b_labels) != set(rows):
        raise SystemExit(f"Cannot merge: {len(rows)-len(primary)-len(b_labels)} pairs remain.")
    if BACKUP.exists():
        raise SystemExit(f"Backup already exists at {BACKUP}; refusing another merge.")
    # Make backup before mutating the canonical labels file.
    BACKUP.write_bytes(audit.LABELS.read_bytes())
    audit.save_labels({**primary, **b_labels})
    print(f"Merged {len(primary)} primary + {len(b_labels)} B = {len(rows)} into {audit.LABELS}")
    print(f"Pre-merge labels backed up at {BACKUP}")
    print("Run audit.py progress, perform annotation QC, and coordinate independent agreement before freeze.")


def main():
    parser = argparse.ArgumentParser(description="Control A v2 Teammate B handoff")
    parser.add_argument("command", choices=("prepare", "label", "progress", "merge"))
    args = parser.parse_args()
    rows = get_verified_rows()
    {"prepare": prepare, "label": do_label, "progress": progress, "merge": merge}[args.command](rows)


if __name__ == "__main__":
    main()
