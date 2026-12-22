"""Revision ratings, ordinal agreement and participant-level study analysis."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from .schemas import index
from .statistics import compare_units, number, describe

DIMENSIONS = ("trigger_consistency", "type_relevance", "clarification_usefulness",
              "actionability", "naturalness")
OUTCOMES = ("identification_seconds", "identification_correct", "understanding_correct",
            "revision_correct", "ambiguity_resolution", "revision_quality", "subjective_rating")


def rating(value):
    if type(value) is not int or not 1 <= value <= 5:
        raise ValueError("Ratings must be integers from 1 to 5")
    return value


def weighted_kappa(pairs):
    if not pairs:
        return None
    a, b = (Counter(col) for col in zip(*pairs))
    observed = mean((x - y) ** 2 for x, y in pairs)
    expected = sum((x - y) ** 2 * nx * ny for x, nx in a.items() for y, ny in b.items()) / len(pairs) ** 2
    return 1 - observed / expected if expected else None


def evaluate_ratings(records):
    ratings = defaultdict(dict)
    for record in records:
        sample, reviewer = record["sample_id"], record["reviewer_id"]
        if not isinstance(sample, str) or not sample or not isinstance(reviewer, str) or not reviewer:
            raise ValueError("Missing sample or reviewer ID")
        if sample in ratings[reviewer]:
            raise ValueError("Duplicate review")
        scores = record.get("scores", {})
        ratings[reviewer][sample] = {d: rating(scores[d]) for d in DIMENSIONS if scores.get(d) is not None}
    agreement = []
    for a, b in combinations(sorted(ratings), 2):
        common = sorted(ratings[a].keys() & ratings[b].keys())
        for dim in DIMENSIONS:
            values = [(ratings[a][sid][dim], ratings[b][sid][dim]) for sid in common
                      if dim in ratings[a][sid] and dim in ratings[b][sid]]
            agreement.append({"reviewers": [a, b], "dimension": dim, "n": len(values),
                              "common_review_records": len(common), "missing_pairs": len(common) - len(values),
                              "quadratic_weighted_kappa": weighted_kappa(values),
                              "exact_agreement": mean(x == y for x, y in values) if values else None})
    dimensions = {}
    for d in DIMENSIONS:
        observed = [score[d] for group in ratings.values() for score in group.values() if d in score]
        dimensions[d] = {**describe(observed), "missing_scores": len(records) - len(observed)}
    return {"dimensions": dimensions, "agreement": agreement, "reviews": records}


def evaluate_study(participant_records, task_records, design, tests=None, confidence=0.95, *, extra_outcomes=()):
    outcomes = OUTCOMES + tuple(extra_outcomes)
    if design not in ("independent", "crossover"):
        raise ValueError("Choose independent or crossover design")
    participants = index(participant_records, "participant_id")
    for record in participants.values():
        if not isinstance(record["background"], dict):
            raise ValueError("Participant background must be an object")
    tests = tests or {}
    if set(tests) - set(outcomes):
        raise ValueError("Test specified for unknown outcome")
    rows, conditions, seen = defaultdict(list), defaultdict(set), set()
    missing_tasks = defaultdict(list)
    for row in task_records:
        participant, task, condition = row["participant_id"], row["task_id"], row["condition"]
        period = row.get("period")
        if participant not in participants or not isinstance(task, str) or not task or condition not in ("control", "assisted"):
            raise ValueError("Invalid study task identity or condition")
        if design == "crossover" and (type(period) is not int or period < 1):
            raise ValueError("Crossover records require positive integer periods")
        identity = (participant, task, period)
        if identity in seen:
            raise ValueError("Duplicate task record")
        seen.add(identity)
        conditions[participant].add(condition)
        for outcome in outcomes:
            v = row.get(outcome)
            if v is None:
                missing_tasks[outcome].append({"participant_id": participant, "task_id": task,
                                               "condition": condition, "period": period})
                continue
            if outcome.endswith("_correct"):
                if type(v) is not bool:
                    raise ValueError(f"{outcome} requires a Boolean value")
                v = int(v)
            elif outcome.endswith("_seconds"):
                if number(v) < 0:
                    raise ValueError("Negative task time")
            else:
                v = rating(v)
            rows[participant, condition, outcome].append(v)
    if design == "independent" and any(len(c) > 1 for c in conditions.values()):
        raise ValueError("A participant occurs in both independent arms")
    output = {}
    for outcome in outcomes:
        arms = {condition: {pid: mean(rows[pid, condition, outcome]) for pid in participants
                            if rows[pid, condition, outcome]}
                for condition in ("control", "assisted")}
        a, b = arms["control"], arms["assisted"]
        if design == "crossover":
            ids = sorted(a.keys() & b.keys())
            comparison = compare_units([a[i] for i in ids], [b[i] for i in ids],
                                       "paired", tests.get(outcome, "none"), confidence)
        else:
            comparison = compare_units(list(a.values()), list(b.values()), "independent",
                                       tests.get(outcome, "none"), confidence)
        output[outcome] = {"values_by_participant": arms,
                           "missing_in_observed_condition": {
                               c: sorted(pid for pid, assigned in conditions.items() if c in assigned and pid not in arms[c])
                               for c in arms},
                           "unpaired_with_observations": sorted(a.keys() ^ b.keys()) if design == "crossover" else [],
                           "missing_task_outcome_count": len(missing_tasks[outcome]),
                           "missing_task_outcomes": missing_tasks[outcome],
                           "comparison": comparison}
    return {"design": design, "outcomes": output, "participants": participant_records,
            "participants_without_tasks": sorted(participants.keys() - conditions.keys()), "tasks": task_records}

