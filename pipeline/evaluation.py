"""Post-run evaluation adapter; excluded from the localization dependency graph."""
from evaluation.localization import evaluate_localization

def evaluate(gold_records, prediction_records, *, eta=0.6, delta=0.5):
    return evaluate_localization(gold_records,prediction_records,eta=eta,delta=delta)
