"""Score a frozen set of hand-written Vietnamese questions on a local ONNX release bundle."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from bankserve.contracts import (
    NORMALIZATION,
    Backend,
    Bundle,
    Route,
    check_logits,
    decide,
    load_bundle,
    needs_person,
    normalize,
    softmax,
)
from bankserve.data.tfidf import Tfidf

ROOT = Path(__file__).resolve().parents[1]
# "hard" was written before the review rules existed. Changing the rules to fit it ends its use as a check.
SETS = {
    "probe": (
        "probe_vi.jsonl",
        "dcf2462bae44659b8c3f1bfffe00c6c1482067fce6eed1ef509d729b626cd41e",
        dict.fromkeys(("ordinary", "informal", "negation", "ambiguous", "out_of_domain"), 8),
    ),
    "hard": (
        "hard_cases_vi.jsonl",
        "05f381f06e3eacfddff77b8642c4ec25e6129ba6f367ef505fb9db50f6792dea",
        {
            "negation": 15,
            "two_requests": 15,
            "no_information": 10,
            "out_of_domain": 10,
            "ordinary_with_negation_words": 10,
        },
    ),
}
SPLITS = ("train", "dev", "test")


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    group: str
    text: str
    expected_label: str | None
    expected_route: Route
    mandatory: bool = False  # a suggestion here blocks a release that nobody reviews


def load_cases(name: str = "probe") -> list[Case]:
    file, sha256, groups = SETS[name]
    raw = Path(__file__).with_name(file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{file} differs from its frozen SHA-256")
    cases = [Case.model_validate_json(line) for line in raw.splitlines()]
    if Counter(case.group for case in cases) != groups:
        raise ValueError(f"expected {groups} cases per group")
    if len({case.id for case in cases}) != len(cases) or any(not case.id for case in cases):
        raise ValueError("each case needs a unique ID")
    keys = {normalize(case.text) for case in cases}
    if "" in keys or len(keys) != len(cases):
        raise ValueError("texts must be nonempty and distinct after normalization")
    if any(case.expected_label is None and case.expected_route != "human_review" for case in cases):
        raise ValueError("an unlabeled case must expect human review")
    return cases


def overlap_counts(cases: list[Case], manifest: dict) -> dict[str, int]:
    if manifest["normalization"] != NORMALIZATION:
        raise ValueError("split manifest uses different normalization")
    # prepare() fingerprints the normalized Vietnamese text, so the split text stays unread.
    fingerprints = {hashlib.sha256(normalize(case.text).encode("utf-8")).hexdigest() for case in cases}
    counts = {}
    for name in SPLITS:
        split = manifest["splits"][name]
        if len(split["fingerprint"]) != len(split["sample_id"]):
            raise ValueError(f"incomplete fingerprints in {name} manifest")
        counts[name] = len(fingerprints.intersection(split["fingerprint"]))
    return counts


def _counts(rows: list[dict]) -> dict[str, int]:
    return {
        "total": len(rows),
        "labels_expected": sum(row["label_correct"] is not None for row in rows),
        "labels_correct": sum(row["label_correct"] is True for row in rows),
        "routes_correct": sum(row["route_correct"] for row in rows),
        "suggestions": sum(row["route"] == "suggest" for row in rows),
        "wrong_suggestions": sum(row["wrong_suggestion"] for row in rows),
    }


async def evaluate(cases: list[Case], bundle: Bundle, backend: Backend) -> dict:
    if any(case.expected_label is not None and case.expected_label not in bundle.labels for case in cases):
        raise ValueError("an expected label is outside this bundle's label set")
    tfidf = Tfidf(bundle.vocab, bundle.idf)
    rows = []
    for case in cases:
        text = normalize(case.text)
        features = tfidf.transform_one(text)
        label, score, route = None, None, "human_review"
        if features.any():
            logits = await backend.infer(features, timeout_s=1.0)
            check_logits(logits, 1, bundle.n_labels)
            index = int(logits[0].argmax())
            label = bundle.labels[index]
            score = float(softmax(logits[0])[index])
            if not needs_person(text):
                route = decide(score, bundle.threshold)
        label_correct = None if case.expected_label is None else label == case.expected_label
        rows.append(
            {
                "id": case.id,
                "group": case.group,
                "expected_label": case.expected_label,
                "expected_route": case.expected_route,
                "mandatory": case.mandatory,
                "label": label,
                "score": score,
                "route": route,
                "label_correct": label_correct,
                "route_correct": route == case.expected_route,
                "wrong_suggestion": route == "suggest"
                and (label_correct is False or case.expected_route == "human_review"),
            }
        )
    return {
        "groups": {
            group: _counts([row for row in rows if row["group"] == group])
            for group in dict.fromkeys(case.group for case in cases)
        },
        "overall": _counts(rows),
        "mandatory": _counts([row for row in rows if row["mandatory"]]),
        "cases": rows,
    }


async def _run(cases: list[Case], bundle: Bundle) -> dict:
    from bankserve.runtime.ort_backend import OrtBackend

    backend = OrtBackend(
        bundle.model_path,
        model_version=bundle.sha256,
        n_features=bundle.n_features,
        n_labels=bundle.n_labels,
    )
    try:
        return await evaluate(cases, bundle, backend)
    finally:
        await backend.close()


def _print_table(report: dict) -> None:
    print(f"{'Group':<28} {'Top-1':>7} {'Route':>7} {'Wrong/Suggested':>16}")
    for group, counts in (
        *report["groups"].items(),
        ("overall", report["overall"]),
        ("mandatory", report["mandatory"]),
    ):
        labels = (
            f"{counts['labels_correct']}/{counts['labels_expected']}" if counts["labels_expected"] else "-"
        )
        routes = f"{counts['routes_correct']}/{counts['total']}"
        wrong = f"{counts['wrong_suggestions']}/{counts['suggestions']}"
        print(f"{group:<28} {labels:>7} {routes:>7} {wrong:>16}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bundle", type=Path, help="verified FP32 or INT8 bundle directory")
    mode.add_argument("--check-overlap", action="store_true", help="count matches in the processed manifest")
    parser.add_argument("--cases", choices=SETS, default="probe")
    args = parser.parse_args()
    cases = load_cases(args.cases)
    if args.check_overlap:
        manifest = json.loads((ROOT / "data/processed/manifest.json").read_text("utf-8"))
        counts = overlap_counts(cases, manifest)
        print(json.dumps(counts))
        return int(any(counts.values()))

    bundle = load_bundle(args.bundle)
    model_format = bundle.manifest["model_format"]
    if model_format not in ("fp32", "int8"):
        parser.error("expected an FP32 or INT8 bundle")
    report = asyncio.run(_run(cases, bundle))
    report.update(
        model_format=model_format,
        bundle_sha256=bundle.sha256,
        case_set=args.cases,
        cases_sha256=SETS[args.cases][1],
        threshold=bundle.threshold,
    )
    output = ROOT / "artifacts/probe" / f"{args.cases}-{model_format}-{bundle.sha256}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", "utf-8", newline="\n")
    _print_table(report)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
