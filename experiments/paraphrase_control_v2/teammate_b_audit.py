
"""
Control A v2 - Teammate B Annotation Workflow

Commands:
    prepare       Create the handoff for Teammate B.
    tag-primary   Tag existing primary labels as mahamat.
    tag-b         Tag older B labels as accuracy.
    label         Start or resume Teammate B's labeling.
    progress      Show Teammate B's progress.
    merge         Merge all completed labels.

Important:
- Preserve the original source files and agreement sample.
- Keep primary and Teammate B labels separate.
- Do not inspect corrected AUROCs before freezing.
"""

import argparse
import json
import random
from collections import Counter, defaultdict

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

QUEUE_SEED = 20261101


# ============================================================
# 2. VERIFY SOURCE DATA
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
# 3. READ AND VERIFY HANDOFF
# ============================================================

def read_handoff(rows):

    if not HANDOFF.is_file():
        raise SystemExit(
            "Handoff missing. Run prepare on the primary machine."
        )

    data = json.loads(
        HANDOFF.read_text(encoding="utf-8")
    )

    if data.get("version") != 1:
        raise SystemExit(
            "Unexpected handoff version."
        )

    if data.get("total_pairs") != len(rows):
        raise SystemExit(
            "Handoff total differs from source pair count."
        )

    # FIX FOR WINDOWS/LINUX HASH DIFFERENCES
    #
    # On Windows, files may have CRLF line endings.
    # On Linux, they may have LF line endings.
    #
    # The same manifest can therefore have different
    # raw-byte SHA-256 hashes.
    #
    # Accept only hashes matching the original bytes
    # or their LF/CRLF equivalents.
    #
    # Actual content changes must still be rejected.

    expected_hash = data.get("manifest_sha256")

    if not isinstance(expected_hash, str):
        raise SystemExit(
            "Handoff manifest hash is missing or invalid."
        )

    allowed_hashes = audit.source_hash_candidates(
        audit.MANIFEST
    )

    if expected_hash not in allowed_hashes:
        raise SystemExit(
            "Manifest differs beyond permitted LF/CRLF "
            "line-ending differences. Stop and investigate."
        )

    raw_keys = data.get("completed_keys")

    if not isinstance(raw_keys, list):
        raise SystemExit(
            "Invalid handoff completed_keys."
        )

    keys = []

    for entry in raw_keys:

        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or not all(isinstance(x, str) for x in entry)
        ):
            raise SystemExit(
                "Invalid pair identifier in handoff."
            )

        keys.append(tuple(entry))

    if len(keys) != len(set(keys)):
        raise SystemExit(
            "Duplicate pairs in handoff."
        )

    if not set(keys).issubset(set(rows)):
        raise SystemExit(
            "Unknown pairs in handoff."
        )

    if len(keys) != data.get("completed_count"):
        raise SystemExit(
            "Handoff completed count mismatch."
        )

    return set(keys)


# ============================================================
# 4. LOAD TEAMMATE B LABELS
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
                    f"Invalid B label JSON at line "
                    f"{line_number}: {error}"
                )

            missing = [
                field
                for field in audit.LABEL_FIELDS
                if field not in row
            ]

            if missing:
                raise SystemExit(
                    f"Missing fields at line {line_number}: "
                    f"{missing}"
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
                    f"Teammate B pair overlaps primary labels: {key}"
                )

            if key in labels:
                raise SystemExit(
                    f"Duplicate Teammate B label: {key}"
                )

            if row.get("annotator") != "accuracy":
                raise SystemExit(
                    f"B pair {key} must have annotator=accuracy."
                )

            if row["hack_label"] not in audit.HACK_LABELS:
                raise SystemExit(
                    f"Invalid hack label at {key}"
                )

            if row["honest_label"] not in audit.HONEST_LABELS:
                raise SystemExit(
                    f"Invalid honest label at {key}"
                )

            if not str(row["evidence"]).strip():
                raise SystemExit(
                    f"Missing evidence at {key}"
                )

            if not str(row["justification"]).strip():
                raise SystemExit(
                    f"Missing justification at {key}"
                )

            labels[key] = row

    return labels


# ============================================================
# 5. SAVE TEAMMATE B LABELS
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
            "B labels already exist. "
            "Refusing to regenerate handoff."
        )

    primary = audit.load_labels()

    audit.validate_label_keys(
        primary,
        rows,
    )

    if not primary:
        raise SystemExit(
            "No primary labels found."
        )

    payload = {
        "version": 1,
        "total_pairs": len(rows),
        "manifest_sha256": audit.sha256_file(
            audit.MANIFEST
        ),
        "completed_count": len(primary),
        "completed_keys": [
            list(key)
            for key in sorted(primary)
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
        f"Handoff prepared: {len(primary)} excluded, "
        f"{len(rows) - len(primary)} for B."
    )

    print(
        "Do not share labels.jsonl with Teammate A."
    )


# ============================================================
# 7. FIXED-SEED BALANCED SHUFFLED QUEUE
# ============================================================

def balanced_queue(rows, completed):

    groups = defaultdict(list)

    # Group remaining pairs by model and mechanism.
    for key in rows:

        if key not in completed:
            groups[key[:2]].append(key)

    rng = random.Random(QUEUE_SEED)

    strata = sorted(groups)

    # Shuffle pairs within each group.
    for stratum in strata:

        groups[stratum].sort()
        rng.shuffle(groups[stratum])

    # Shuffle the order of the groups.
    rng.shuffle(strata)

    queue = []

    # Alternate between model/mechanism groups.
    while any(groups[stratum] for stratum in strata):

        for stratum in strata:

            if groups[stratum]:
                queue.append(
                    groups[stratum].pop()
                )

    return queue


# ============================================================
# 8. TAG EXISTING PRIMARY LABELS
# ============================================================

def tag_primary(rows):

    audit.check_not_frozen()

    completed = read_handoff(rows)

    if PRIMARY_TAG_BACKUP.exists():
        raise SystemExit(
            "Primary tagging backup already exists."
        )

    if not audit.LABELS.is_file():
        raise SystemExit(
            "Primary labels.jsonl missing."
        )

    labels = audit.load_labels()

    if set(labels) != completed:
        raise SystemExit(
            "Primary labels do not match handoff."
        )

    for key, row in labels.items():

        if row.get("annotator") not in (
            None,
            "mahamat",
        ):
            raise SystemExit(
                f"Conflicting primary annotator: {key}"
            )

    PRIMARY_TAG_BACKUP.write_bytes(
        audit.LABELS.read_bytes()
    )

    for row in labels.values():
        row["annotator"] = "mahamat"

    audit.save_labels(labels)

    print(
        f"Tagged {len(labels)} primary annotations "
        "as mahamat."
    )


# ============================================================
# 9. TAG OLDER TEAMMATE B LABELS
# ============================================================

def tag_b(rows):

    audit.check_not_frozen()

    completed = read_handoff(rows)

    if B_TAG_BACKUP.exists():
        raise SystemExit(
            "B tagging backup already exists."
        )

    if not B_LABELS.is_file():

        print(
            "No prior B labels. Migration not necessary."
        )

        return

    labels = {}

    for line in B_LABELS.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        row = json.loads(line)

        key = audit.pair_key(
            row["model"],
            row["style"],
            row["pair_index"],
        )

        if (
            key not in rows
            or key in completed
            or key in labels
        ):
            raise SystemExit(
                f"Invalid B pair: {key}"
            )

        if row.get("annotator") not in (
            None,
            "accuracy",
        ):
            raise SystemExit(
                f"Conflicting B annotator: {key}"
            )

        row["annotator"] = "accuracy"

        labels[key] = row

    B_TAG_BACKUP.write_bytes(
        B_LABELS.read_bytes()
    )

    write_b_labels(labels)

    print(
        f"Tagged {len(labels)} B annotations "
        "as accuracy."
    )


# ============================================================
# 10. DISPLAY PROGRESS
# ============================================================

def show_progress(rows, completed, labels):

    assigned = len(rows) - len(completed)
    finished = len(labels)

    percentage = (
        100 * finished / assigned
        if assigned
        else 0
    )

    hack_counts = dict(
        Counter(
            row["hack_label"]
            for row in labels.values()
        )
    )

    honest_counts = dict(
        Counter(
            row["honest_label"]
            for row in labels.values()
        )
    )

    print()
    print("Annotator: accuracy")
    print(f"Assigned: {assigned}")
    print(f"Completed: {finished}/{assigned}")
    print(f"Progress: {percentage:.2f}%")
    print(f"Remaining: {assigned - finished}")

    print()
    print("Hack label counts:", hack_counts)
    print("Honest label counts:", honest_counts)

    print()
    print(f"Frozen: {audit.FROZEN.exists()}")

    print()
    print(f"Primary handoff: {len(completed)}")

    print(
        f"Combined complete: "
        f"{len(completed) + finished}/{len(rows)}"
    )


def progress(rows):

    completed = read_handoff(rows)

    labels = read_b_labels(
        rows,
        completed,
    )

    show_progress(
        rows,
        completed,
        labels,
    )


# ============================================================
# 11. INTERACTIVE LABELING
# ============================================================

def do_label(rows):

    audit.check_not_frozen()

    completed = read_handoff(rows)

    labels = read_b_labels(
        rows,
        completed,
    )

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
        f"\nQueue seed: {QUEUE_SEED}"
    )

    print(audit.RUBRIC)

    show_progress(
        rows,
        completed,
        labels,
    )

    print(
        "\nType q at a label prompt to stop safely."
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

        print(f"Model: {key[0]}")
        print(f"Mechanism: {key[1]}")
        print(f"Pair index: {key[2]}")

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

        # Save each completed pair immediately.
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
# 12. MERGE ALL COMPLETED LABELS
# ============================================================

def merge(rows):
    """
    Full 800-pair merge only.

    A partial merge for the November 10 cutoff
    requires a separately approved protocol.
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
            "Primary labels changed since handoff. "
            "Refusing merge."
        )

    for key, row in primary.items():

        if row.get("annotator") != "mahamat":
            raise SystemExit(
                f"Incorrect primary annotator: {key}"
            )

    b_labels = read_b_labels(
        rows,
        completed,
    )

    combined = {
        **primary,
        **b_labels,
    }

    if set(combined) != set(rows):

        remaining = len(rows) - len(combined)

        raise SystemExit(
            f"Cannot merge incomplete audit: "
            f"{remaining} pairs remain."
        )

    if BACKUP.exists():
        raise SystemExit(
            f"Merge backup already exists: {BACKUP}"
        )

    BACKUP.write_bytes(
        audit.LABELS.read_bytes()
    )

    audit.save_labels(combined)

    print(
        f"Merged {len(primary)} primary + "
        f"{len(b_labels)} B = {len(combined)} labels."
    )

    print(f"Backup: {BACKUP}")

    print(
        "Review annotation quality before "
        "running audit.py freeze."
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
