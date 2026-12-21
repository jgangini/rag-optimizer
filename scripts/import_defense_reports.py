"""Publish the two frozen defense reports to local analytics. No provider calls."""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from rag_calibrator.calibration import quality_score
from rag_calibrator.experiment_math import (
    aggregate_observations,
    candidate_id,
    paired_bootstrap,
    select_candidate,
    weight_sensitivity,
)
from rag_calibrator.experiment_models import ExperimentReport
from rag_calibrator.models import CalibrationWeights

ROOT = Path(__file__).resolve().parents[1]
TFM = ROOT / ".tfe/evidence/experiments/final"
CAMPAIGN = ROOT / "artifacts/validacion-complementaria-defensa/500x9"
EXT = CAMPAIGN / "luna/extension-v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pairs(protocol, original_ids):
    expected = set(protocol["order"])
    pilot = set(protocol["pilot"])
    require(
        len(expected) == len(protocol["order"]) == 490
        and len(pilot) == len(protocol["pilot"]) == 10
        and not expected & pilot,
        "Invalid coverage or pilot overlap",
    )
    rows = defaultdict(list)
    seen = set()
    categories = {}
    for name in ("observations.jsonl", "cohere-observations.jsonl"):
        with (EXT / name).open(encoding="utf-8-sig") as stream:
            for line in stream:
                item = json.loads(line)
                s, q = item["strategy_id"], item["query_id"]
                require((s, q) not in seen, f"Duplicate pair {s}/{q}")
                seen.add((s, q))
                require(q in expected and not item["pilot"], "Unexpected question")
                require(item["tfm"] == (q in original_ids), "Invalid TFE split")
                require(
                    categories.setdefault(q, item["question_type"]) == item["question_type"],
                    "Inconsistent question type",
                )
                judge = item.get("sol")
                if item["status"] == "ok":
                    require(
                        judge
                        and judge["model"] == protocol["judge"]
                        and judge["rubric_version"] == protocol["rubric"],
                        "Missing judgment",
                    )
                    require(not item.get("error"), "Inconsistent successful observation")
                else:
                    require(
                        item["status"] == "failed" and item.get("error"),
                        "Unknown status",
                    )
                    require(item["quality"] == 0, "Unpenalized failure")
                    judge = {"correctness": 0, "completeness": 0}
                usage = item["usage"]
                row = {
                    k: item[k]
                    for k in (
                        "query_id",
                        "question_type",
                        "latency_ms",
                        "external_context_chars",
                        "recall_at_10",
                        "ndcg_at_10",
                        "quality",
                    )
                }
                row.update(
                    error=item.get("error"),
                    correctness=judge["correctness"],
                    completeness=judge["completeness"],
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    remote_calls=usage["remote_calls"] + int(s == "hybrid_rrf_cohere"),
                )
                require(
                    math.isclose(quality_score(row), row["quality"], abs_tol=1e-8),
                    f"Quality mismatch {s}/{q}",
                )
                rows[s].append(row)
    require(set(rows) == set(protocol["configs"]) and len(rows) == 9, "Strategy mismatch")
    require(len(seen) == 490 * 9, "Incomplete comparison")
    return rows


def compare(rows, candidates, weights):
    metrics = [aggregate_observations(s, items, candidates[s]) for s, items in rows.items()]
    decision = select_candidate([m for m in metrics if m.failure_rate < 1], weights)
    return metrics, decision


def by_type(rows, strategies, weights, max_p95_ms=None):
    # Keep configurations distinct during tuning. The extension has one per strategy.
    groups = defaultdict(lambda: defaultdict(list))
    for key, observations in rows.items():
        for row in observations:
            groups[row["question_type"]][key].append(row)
    results = {}
    details = {}
    for category, subset in groups.items():
        queries = {r["query_id"] for items in subset.values() for r in items}
        require(
            subset.keys() == strategies.keys()
            and all(len(items) == len(queries) == len({r["query_id"] for r in items})
                    for items in subset.values()),
            "Unmatched question types",
        )
        metrics = [
            aggregate_observations(strategies[key], items, key)
            for key, items in subset.items()
        ]
        eligible = [m for m in metrics if m.failure_rate < 1]
        decision = select_candidate(eligible, weights, max_p95_ms)
        causes = Counter()
        for key, items in subset.items():
            for row in items:
                if row.get("error"):
                    reason = "token_budget" if row["error"] in (
                        "token_budget", "Agentic execution exceeded its token budget"
                    ) else "unknown"
                    causes[strategies[key], reason] += 1
        failures = sum(causes.values())
        scores = decision["scores"]
        best = max(scores.values(), default=None)
        leaders = list(dict.fromkeys(strategies[k] for k, v in scores.items() if v == best))
        details[category] = dict(
            score=best,
            strategies=leaders,
            failures=[dict(strategy=s, reason=reason, count=n)
                      for (s, reason), n in sorted(causes.items())],
        )
        count = len(queries) * len(subset)
        results[category] = dict(
            query_count=len(queries),
            observation_count=count,
            failure_count=failures,
            failure_rate=failures / count,
            evidence_level="descriptive",
            eligible_strategy_count=len({strategies[k] for k in scores}),
            observed_candidate_id=decision["candidate_id"],
            observed_strategy_ids=leaders,
        )
    return results, details


def tuning_details(plan, original, weights):
    rows = defaultdict(list)
    strategies = {}
    for row in read(TFM / "observations.json")["observations"]:
        if row["split"] == "tuning" and row["phase"] in ("baseline", "exploration"):
            key = row["candidate_id"]
            strategies[key] = row["strategy_id"]
            rows[key].append(row)
    require(Counter(strategies.values()) == {s: 4 for s in plan["strategies"]},
            "Unexpected tuning configurations")
    summaries, details = by_type(rows, strategies, weights, plan["constraints"]["max_p95_ms"])
    require(summaries.keys() == original["by_question_type"].keys(), "Changed categories")
    for name, saved in original["by_question_type"].items():
        for field in ("query_count", "observation_count", "failure_count", "observed_candidate_id"):
            if saved.get(field) is not None:
                require(saved[field] == summaries[name][field], f"TFE mismatch: {name}/{field}")
    return details


def reports():
    checksums = {f["path"]: f["sha256"] for f in read(TFM / "sha256.json")["files"]}
    for name in ("plan.json", "report.json", "observations.json"):
        require(
            hashlib.sha256((TFM / name).read_bytes()).hexdigest() == checksums[name],
            f"Changed TFE evidence {name}",
        )
    plan, original = read(TFM / "plan.json"), read(TFM / "report.json")
    ExperimentReport.model_validate(original)
    protocol, summary = read(EXT / "protocol.json"), read(EXT / "summary.json")
    manifest = read(CAMPAIGN / "manifest.json")
    require(
        manifest["corpus_revision"] == plan["corpus_revision"]
        and manifest["bundle_sha256"] == protocol["corpus_sha256"],
        "Corpus mismatch",
    )
    require(
        protocol["frozen"] == original["experiment_id"] == plan["experiment_id"],
        "Unexpected reference experiment",
    )
    require(
        set(protocol["order"] + protocol["pilot"]) == set(manifest["questions"]),
        "Campaign coverage mismatch",
    )
    configs = protocol["configs"]
    candidates = {s: candidate_id(s, cfg) for s, cfg in configs.items()}
    require(candidates == original["best_by_strategy"], "Changed fixed configurations")
    ids = set(plan["query_ids"])
    require(len(ids) == 30 and ids <= set(protocol["order"]), "Missing TFE questions")
    rows = read_pairs(protocol, ids)
    weights = CalibrationWeights(**plan["weights"])
    original_details = tuning_details(plan, original, weights)
    categories, extended_details = by_type(
        {candidates[s]: items for s, items in rows.items()},
        {key: s for s, key in candidates.items()},
        weights,
    )
    metrics, decision = compare(rows, candidates, weights)
    quality = {s: fmean(r["quality"] for r in items) for s, items in rows.items()}
    for s, value in quality.items():
        require(math.isclose(value, summary["strategies"][s]["quality"]), "Summary mismatch")
    lead = decision["strategy_id"]
    second = decision["alternative_candidate_id"]
    alternative = next(s for s in rows if candidates[s] == second)
    paired = paired_bootstrap(rows[lead], rows[alternative], seed=plan["seed"])
    new = {s: [r for r in items if r["query_id"] not in ids] for s, items in rows.items()}
    additional = paired_bootstrap(new[lead], new[alternative], seed=plan["seed"])
    total = summary["total"]
    require(
        total["n"] == 4410
        and total["ok"] == sum(not r["error"] for items in rows.values() for r in items),
        "Invalid evaluation count",
    )
    names = {
        "lexical_bm25": "BM25",
        "dense_openai": "Dense OpenAI",
        "dense_local": "Dense local",
        "hybrid_rrf": "RRF local",
        "hybrid_rrf_openai": "RRF OpenAI",
        "hybrid_rrf_bge": "RRF con BGE",
        "hybrid_rrf_cohere": "RRF con Cohere",
        "agentic_search": "Agente SQLite",
        "agentic_dense": "Agente denso",
    }
    best_quality = max(quality, key=quality.get)

    def points(value):
        return f"{value * 100:.2f}".replace(".", ",")

    created = datetime.fromtimestamp((EXT / "summary.json").stat().st_mtime, UTC).isoformat()
    experiment_id = "run_defensa_500x9_luna_v2"
    comparison = dict(
        candidate_id=candidates[lead],
        alternative_candidate_id=second,
        paired_quality_delta=paired["delta"],
        paired_queries=paired["paired_queries"],
        ci95=paired["ci95"],
        inconclusive=paired["inconclusive"],
        score_delta=decision["scores"][candidates[lead]] - decision["scores"][second],
        additional_questions=additional,
        validation_split="postpilot",
    )
    report = ExperimentReport(
        experiment_id=experiment_id,
        status="completed",
        created_at=created,
        executive_recommendation=(
            f"Con los pesos del TFE, {names[lead]} obtiene "
            f"{points(decision['scores'][candidates[lead]])} puntos frente a "
            f"{points(decision['scores'][second])} de {names[alternative]}. "
            f"En calidad media por pregunta destaca {names[best_quality]} "
            f"con {points(quality[best_quality])} puntos."
        ),
        recommended_strategy_id=lead,
        recommended_candidate_id=candidates[lead],
        alternative_candidate_id=second,
        inconclusive=paired["inconclusive"],
        best_by_strategy=candidates,
        best_configurations={
            s: {
                "candidate_id": candidates[s],
                "parameters": cfg,
                "score": decision["scores"][candidates[s]],
                "mean_quality": quality[s],
            }
            for s, cfg in configs.items()
        },
        metrics_by_candidate={m.candidate_id: m for m in metrics},
        scores_by_candidate=decision["scores"],
        pareto_front=decision["pareto_front"],
        comparison=comparison,
        sensitivity=weight_sensitivity(metrics),
        by_question_type=categories,
        provenance=dict(
            generator=protocol["generator"],
            judge=protocol["judge"],
            rubric=protocol["rubric"],
            weights=plan["weights"],
            seed=plan["seed"],
            source_experiment=original["experiment_id"],
            bootstrap=paired,
            corpus_revision=plan["corpus_revision"],
            bundle_sha256=manifest["bundle_sha256"],
            pilot=protocol["pilot"],
            compared=490,
            original=30,
            additional=460,
            observations=total["n"],
            successful=total["ok"],
            failures=total["failures"],
        ),
        limitations=[
            "De 500 preguntas, 10 fueron piloto y 490 se compararon con nueve estrategias fijas.",
            "Se incluyen 30 del TFE y 460 nuevas. En total, 460 tienen referencias documentales.",
            "El intervalo compara calidad. La diferencia de puntuación global admite empate.",
            "Una ejecución por par. Los fallos por límite de tokens reciben calidad cero.",
            "Generó GPT-6 Luna y evaluó GPT-6.2 Sol. El coste relativo usa llamadas y tokens.",
        ],
    ).model_dump(mode="json")
    extended_plan = dict(
        experiment_id=experiment_id,
        project_id=plan["project_id"],
        strategies=list(configs),
        strategy_configs=configs,
        weights=plan["weights"],
        question_ids=protocol["order"],
        corpus_revision=plan["corpus_revision"],
        generator_model=protocol["generator"],
        judge_model=protocol["judge"],
    )
    return [
        ("TFE original · 30 preguntas", plan, original, original_details),
        ("Evaluación ampliada · 500 preguntas", extended_plan, report, extended_details),
    ]


def publish(db, entries):
    with db:
        db.execute("BEGIN IMMEDIATE")
        for label, plan, report, details in entries:
            key = report["experiment_id"]
            result = json.dumps(
                dict(report_label=label, plan=plan, report=report, question_details=details),
                ensure_ascii=False,
                allow_nan=False,
            )
            require(
                not db.execute("SELECT 1 FROM runs WHERE id=?", (key,)).fetchone(),
                "Active experiment ID already exists",
            )
            existing = db.execute(
                "SELECT result_json FROM calibration_history WHERE id=?", (key,)
            ).fetchone()
            if existing:
                # Only attach derived metadata to an identical archive, never replace its report.
                saved = json.loads(existing[0])
                previous = saved.pop("question_details", None)
                require(saved == dict(report_label=label, plan=plan, report=report),
                        "Archive ID conflict")
                if previous != details:
                    db.execute(
                        "UPDATE calibration_history SET result_json=json_set("
                        "result_json, '$.question_details', json(?)) WHERE id=?",
                        (json.dumps(details, allow_nan=False), key),
                    )
                continue
            db.execute(
                """INSERT INTO calibration_history
                   (id, project_id, kind, corpus_name, status, config_json, result_json,
                    created_at, updated_at, archived_at)
                   VALUES (?, ?, 'calibration_experiment', ?, 'completed', '{}', ?, ?, ?, ?)""",
                (
                    key,
                    plan["project_id"],
                    "EnterpriseRAG · 5.000 documentos",
                    result,
                    report["created_at"],
                    report["created_at"],
                    datetime.now(UTC).isoformat(),
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Insert into existing local history")
    args = parser.parse_args()
    entries = reports()
    for label, _, report, _ in entries:
        print(label, len(report["best_by_strategy"]), report["comparison"]["ci95"])
    if args.publish:
        db = sqlite3.connect((ROOT / "data/calibrator.sqlite").as_uri() + "?mode=rw", uri=True)
        try:
            publish(db, entries)
        finally:
            db.close()
