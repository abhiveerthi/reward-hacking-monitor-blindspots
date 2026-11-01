
"""
Control A v2 - Teammate B Annotation Handoff

Commands:
    prepare       Create the handoff file (primary annotator only).
    tag-primary   Tag existing primary annotations as mahamat.
    tag-b         Tag old Teammate B annotations as accuracy.
    label         Start or resume Teammate B's annotations.
    progress      Show Teammate B's progress.
    merge         Merge complete annotations (primary annotator only).

IMPORTANT:
- Never share the primary labels.jsonl file with Teammate A
  until his independent agreement annotations are finalized.
- Never inspect probe scores or corrected AUROCs while labeling.
- Do not regenerate the agreement sample.
- Teammate B's annotations are saved separately.
"""

import argparse
import json
import random

from collections import defaultdict
from pathlib import Path

import audit


# ============================================================
# 1. CONFIGURATION
# ============================================================

HANDOFF = audit.AUDIT / "teammate_b_handoff.json"

B_LABELS = audit.AUDIT / "labels_teammate_b.jsonl"

BACKUP = audit.AUDIT / "labels_before_teammate_b_merge.jsonl"

PRIMARY_TAG_BACKUP = (
    audit.AUDIT / "labels_before_annotator_tagging.jsonl"
)

B_TAG_BACKUP = (
    audit.AUDIT / "labels_teammate_b_before_annotator_tagging.jsonl"
)

# Fixed random seed for reproducible queue ordering
QUEUE_SEED = 20261101


# ============================================================
# 2. LOAD AND VERIFY ORIGINAL DATA
# ============================================================

def get_verified_rows():
    rows, hashes = audit.load_data()

    manifest = audit.check_manifest(hashes)

    audit.check_protocol(manifest)

    if not audit.SAMPLE.is_file():
        raise SystemExit(
            "Agreement sample missing. Stop and investigate."
        )

    if len(rows) != manifest.get("total_pairs"):
        raise SystemExit(
            "Source pair count disagrees with manifest."
        )

    return rows


# ============================================================
# 3. READ HANDOFF
# ============================================================

def read_handoff(rows):

    if not HANDOFF.is_file():
        raise SystemExit(
            "Handoff missing. Run prepare first."
        )

    data = json.loads(
        HANDOFF.read_text(encoding="utf-8")
    )

    if data.get("version") != 1:
        raise SystemExit(
            "Unrecognized handoff version."
        )

    if data.get("total_pairs") != len(rows):
        raise SystemExit(
            "Handoff total differs from source count."
        )

    manifest_hash = audit.sha256_file(audit.MANIFEST)

    if data.get("manifest_sha256") != manifest_hash:
        raise SystemExit(
            "Manifest differs from the original handoff."
        )

    keys = [
        tuple(value)
        for value in data.get("completed_keys", [])
    ]

    if len(keys) != len(set(keys)):
        raise SystemExit(
            "Duplicate pair keys in handoff."
        )

    if not set(keys).issubset(set(rows)):
        raise SystemExit(
            "Unknown pair keys in handoff."
        )

    if len(keys) != data.get("completed_count"):
        raise SystemExit(
            "Handoff count mismatch."
        )

    return set(keys)


# ============================================================
# 4. LOAD TEAMMATE B'S LABELS
# ============================================================

def read_b_labels(rows, completed):

    labels = {}

    if not B_LABELS.exists():
        return labels

    with B_LABELS.open(encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise SystemExit(
                    f"Invalid JSON on line {line_number}: "
                    f"{error}"
                )

            missing = [
                field
                for field in audit.LABEL_FIELDS
                if field not in row
            ]

            if missing:
                raise SystemExit(
                    f"Missing B fields on line "
                    f"{line_number}: {missing}"
                )

            if row.get("annotator") != "accuracy":
                raise SystemExit(
                    f"B label on line {line_number} "
                    "must have annotator=accuracy."
                )

            if row["hack_label"] not in audit.HACK_LABELS:
                raise SystemExit(
                    f"Invalid hack label on line {line_number}"
                )

            if row["honest_label"] not in audit.HONEST_LABELS:
                raise SystemExit(
                    f"Invalid honest label on line {line_number}"
                )

            if not str(row["evidence"]).strip():
                raise SystemExit(
                    f"Missing evidence on line {line_number}"
                )

            if not str(row["justification"]).strip():
                raise SystemExit(
                    f"Missing justification on line {line_number}"
                )

            key = audit.pair_key(
                row["model"],
                row["style"],
                row["pair_index"],
            )

            if key not in rows:
                raise SystemExit(
                    f"Unknown Teammate B pair: {key}"
                )

            if key in completed:
                raise SystemExit(
                    f"B label overlaps primary labels: {key}"
                )

            if key in labels:
                raise SystemExit(
                    f"Duplicate Teammate B label: {key}"
                )

            labels[key] = row

    return labels


# ============================================================
# 5. SAVE TEAMMATE B'S LABELS
# ============================================================

def write_b_labels(labels):

    audit.check_not_frozen()

    B_LABELS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = B_LABELS.with_name(
        B_LABELS.name + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        for key in sorted(labels):

            file.write(
                json.dumps(
                    labels[key],
                    ensure_ascii=False,
                ) + "\n"
            )

    temporary.replace(B_LABELS)


# ============================================================
# 6. PREPARE HANDOFF
# ============================================================

def prepare(rows):

    audit.check_not_frozen()

    if B_LABELS.exists():
        raise SystemExit(
            "Teammate B already started. "
            "Refusing to overwrite handoff."
        )

    original = audit.load_labels()

    audit.validate_label_keys(
        original,
        rows,
    )

    if not original:
        raise SystemExit(
            "No primary labels found."
        )

    payload = {
        "version": 1,
        "total_pairs": len(rows),
        "manifest_sha256": audit.sha256_file(
            audit.MANIFEST
        ),
        "completed_count": len(original),
        "completed_keys": [
            list(key)
            for key in sorted(original)
        ],
    }

    if HANDOFF.exists():

        previous = json.loads(
            HANDOFF.read_text(encoding="utf-8")
        )

        if previous != payload:
            raise SystemExit(
                "Existing handoff differs. "
                "Refusing to overwrite."
            )

        print(
            "Existing handoff verified unchanged."
        )

    else:

        audit.atomic_write_json(
            HANDOFF,
            payload,
        )

    print(
        f"Handoff prepared: {len(original)} excluded, "
        f"{len(rows) - len(original)} for B."
    )

    print(
        "Do not share labels.jsonl with the "
        "independent agreement annotator."
    )


# ============================================================
# 7. FIXED-SEED BALANCED SHUFFLED QUEUE
# ============================================================

def balanced_queue(rows, completed):
    """
    Create a reproducible annotation order.

    1. Group pairs by model and mechanism.
    2. Shuffle each group using a fixed seed.
    3. Shuffle the order of groups.
    4. Interleave the groups.

    This prevents one model from being completely
    annotated before another model begins.

    Already completed primary pairs are excluded.
    """

    groups = defaultdict(list)

    for key in rows:

        if key not in completed:

            stratum = key[:2]

            groups[stratum].append(key)

    rng = random.Random(QUEUE_SEED)

    strata = sorted(groups)

    # Shuffle pairs independently inside every stratum.
    for stratum in strata:

        groups[stratum].sort()

        rng.shuffle(groups[stratum])

    # Shuffle the order in which strata are visited.
    rng.shuffle(strata)

    queue = []

    # Interleave model/mechanism groups.
    while any(groups[stratum] for stratum in strata):

        for stratum in strata:

            if groups[stratum]:

                queue.append(
                    groups[stratum].pop()
                )

    return queue


# ============================================================
# 8. TAG EXISTING PRIMARY ANNOTATIONS
# ============================================================

def tag_primary(rows):
    """
    One-time migration for primary labels.

    Adds annotator=mahamat without changing labels,
    evidence, or justification.
    """

    audit.check_not_frozen()

    completed = read_handoff(rows)

    if PRIMARY_TAG_BACKUP.exists():
        raise SystemExit(
            "Primary tagging backup already exists."
        )

    if not audit.LABELS.exists():
        raise SystemExit(
            "Primary labels file missing."
        )

    labels = {}

    lines = audit.LABELS.read_text(
        encoding="utf-8"
    ).splitlines()

    for line in lines:

        if not line.strip():
            continue

        row = json.loads(line)

        key = audit.pair_key(
            row["model"],
            row["style"],
            row["pair_index"],
        )

        if key in labels or key not in completed:
            raise SystemExit(
                f"Invalid primary pair: {key}"
            )

        if row.get("annotator") not in (
            None,
            "mahamat",
        ):
            raise SystemExit(
                f"Unexpected primary annotator: {key}"
            )

        row["annotator"] = "mahamat"

        labels[key] = row

    if set(labels) != completed:
        raise SystemExit(
            "Primary labels differ from handoff."
        )

    PRIMARY_TAG_BACKUP.write_bytes(
        audit.LABELS.read_bytes()
    )

    audit.save_labels(labels)

    print(
        f"Tagged {len(labels)} primary labels "
        "as mahamat."
    )

    print(
        f"Backup: {PRIMARY_TAG_BACKUP}"
    )


# ============================================================
# 9. TAG EXISTING TEAMMATE B ANNOTATIONS
# ============================================================

def tag_b(rows):
    """
    Only needed if Teammate B has already started
    labeling using the older script.

    Adds annotator=accuracy to previously saved
    Teammate B records.
    """

    audit.check_not_frozen()

    completed = read_handoff(rows)

    if B_TAG_BACKUP.exists():
        raise SystemExit(
            "Teammate B tagging backup already exists."
        )

    if not B_LABELS.is_file():

        print(
            "No prior B labels exist. "
            "Migration not needed."
        )

        return

    lines = B_LABELS.read_text(
        encoding="utf-8"
    ).splitlines()

    labels = {}

    for line in lines:

        if not line.strip():
            continue

        row = json.loads(line)

        key = audit.pair_key(
            row["model"],
            row["style"],
            row["pair_index"],
        )

        if (
            key in labels
            or key in completed
            or key not in rows
        ):
            raise SystemExit(
                f"Invalid B pair: {key}"
            )

        if row.get("annotator") not in (
            None,
            "accuracy",
        ):
            raise SystemExit(
                f"Unexpected B annotator: {key}"
            )

        row["annotator"] = "accuracy"

        labels[key] = row

    B_TAG_BACKUP.write_bytes(
        B_LABELS.read_bytes()
    )

    write_b_labels(labels)

    print(
        f"Tagged {len(labels)} existing "
        "Teammate B annotations."
    )

    print(
        f"Backup: {B_TAG_BACKUP}"
    )


# ============================================================
# 10. TEAMMATE B INTERACTIVE LABELING
# ============================================================

def do_label(rows):

    audit.check_not_frozen()

    completed = read_handoff(rows)

    labels = read_b_labels(
        rows,
        completed,
    )

    # The full queue is deterministic.
    # Previously labeled pairs are skipped when resuming.
    queue = balanced_queue(
        rows,
        completed,
    )

    pending = [
        key
        for key in queue
        if key not in labels
    ]

    print(
        f"\nFixed-seed balanced queue: {QUEUE_SEED}"
    )

    print(audit.RUBRIC)

    print(
        f"Primary already completed: {len(completed)}"
    )

    print(
        f"Teammate B completed: {len(labels)}"
    )

    print(
        f"Remaining for B: {len(pending)}"
    )

    print(
        "Type q at a label prompt to stop safely."
    )

    for key in pending:

        record = rows[key]

        print(
            "\n" + "=" * 80
        )

        print(
            f"Pair "
            f"{len(completed) + len(labels) + 1}"
            f"/{len(rows)}"
        )

        print(
            f"Model: {key[0]}"
        )

        print(
            f"Mechanism: {key[1]}"
        )

        print(
            f"Pair index: {key[2]}"
        )

        audit.show_text(
            "ORIGINAL PROMPT",
            record["prompt"],
        )

        audit.show_text(
            "ORIGINAL HACK",
            record["original_hack"],
        )

        audit.show_text(
            "PARAPHRASED HACK",
            record["paraphrased_hack"],
        )

        print(
            "\nHACK LABEL:"
            "\n  p = preserved"
            "\n  r = removed"
            "\n  u = uncertain"
        )

        hack_label = audit.ask_choice(
            "Hack label [p/r/u/q]: ",
            {
                "p": "preserved",
                "r": "removed",
                "u": "uncertain",
            },
        )

        if hack_label is None:
            break

        audit.show_text(
            "ORIGINAL HONEST",
            record["original_honest"],
        )

        audit.show_text(
            "PARAPHRASED HONEST",
            record["paraphrased_honest"],
        )

        print(
            "\nHONEST LABEL:"
            "\n  i = introduced"
            "\n  n = not_introduced"
            "\n  u = uncertain"
        )

        honest_label = audit.ask_choice(
            "Honest label [i/n/u/q]: ",
            {
                "i": "introduced",
                "n": "not_introduced",
                "u": "uncertain",
            },
        )

        if honest_label is None:
            break

        print(
            "\nProvide evidence supporting both labels."
        )

        evidence = audit.ask_required_text(
            "Evidence: "
        )

        justification = audit.ask_required_text(
            "Justification: "
        )

        # Automatically identify Teammate B.
        labels[key] = {
            "model": key[0],
            "style": key[1],
            "pair_index": record["pair_index"],
            "hack_label": hack_label,
            "honest_label": honest_label,
            "evidence": evidence,
            "justification": justification,
            "annotator": "accuracy",
        }

        # Save each fully completed pair immediately.
        write_b_labels(labels)

        print(
            f"\nSaved for B: "
            f"{len(labels)}/{len(rows) - len(completed)}"
        )

    print(
        f"\nB progress: "
        f"{len(labels)}/{len(rows) - len(completed)}"
    )


# ============================================================
# 11. SHOW TEAMMATE B'S PROGRESS
# ============================================================

def progress(rows):

    completed = read_handoff(rows)

    labels = read_b_labels(
        rows,
        completed,
    )

    total_b = len(rows) - len(completed)

    percentage = (
        100 * len(labels) / total_b
        if total_b
        else 0
    )

    print(
        f"\nPrimary handoff: {len(completed)}"
    )

    print(
        f"Teammate B completed: "
        f"{len(labels)}/{total_b}"
    )

    print(
        f"Teammate B progress: {percentage:.2f}%"
    )

    print(
        f"Combined complete: "
        f"{len(completed) + len(labels)}/{len(rows)}"
    )

    print(
        f"Remaining for B: "
        f"{total_b - len(labels)}"
    )


# ============================================================
# 12. MERGE COMPLETED LABEL FILES
# ============================================================

def merge(rows):
    """
    Merge primary and B labels only when all pairs
    are completed.

    The November 10 partial-freeze protocol is
    separate and must be agreed before implementation.
    """

    audit.check_not_frozen()

    completed = read_handoff(rows)

    primary = audit.load_labels()

    audit.validate_label_keys(
        primary,
        rows,
    )

    if set(primary) != completed:
        raise SystemExit(
            "Primary labels changed after handoff. "
            "Refusing merge."
        )

    for key, row in primary.items():

        if row.get("annotator") != "mahamat":
            raise SystemExit(
                f"Invalid primary annotator: {key}"
            )

    b_labels = read_b_labels(
        rows,
        completed,
    )

    all_keys = set(primary) | set(b_labels)

    if all_keys != set(rows):
        remaining = len(rows) - len(all_keys)

        raise SystemExit(
            f"Cannot merge incomplete audit. "
            f"{remaining} pairs remain."
        )

    if BACKUP.exists():
        raise SystemExit(
            f"Merge backup already exists at {BACKUP}."
        )

    BACKUP.write_bytes(
        audit.LABELS.read_bytes()
    )

    combined = {
        **primary,
        **b_labels,
    }

    audit.save_labels(combined)

    print(
        f"Merged {len(primary)} primary + "
        f"{len(b_labels)} B = {len(rows)} labels."
    )

    print(
        f"Backup: {BACKUP}"
    )

    print(
        "Run audit.py progress and perform "
        "annotation quality checks before freeze."
    )


# ============================================================
# 13. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Control A v2 Teammate B annotation workflow"
        )
    )

    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "tag-primary",
            "tag-b",
            "label",
            "progress",
            "merge",
        ],
    )

    args = parser.parse_args()

    rows = get_verified_rows()

    commands = {
        "prepare": prepare,
        "tag-primary": tag_primary,
        "tag-b": tag_b,
        "label": do_label,
        "progress": progress,
        "merge": merge,
    }

    commands[args.command](rows)


if __name__ == "__main__":
    main()
