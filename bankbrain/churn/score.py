"""A minimal churn-risk scorer over Churn_Modelling.csv.

This exists to make the enterprise use case concrete for the chatbot demo
("find at-risk customers and draft retention offers"), not to be a
graded piece of ML work -- see the brief's Section 9 caution against
building more than the core requirements need. Deliberately no
train/test split ceremony, no model registry, no scheduled worker: a
GradientBoostingClassifier trained once, scored once, written to a JSONL
file the Console can read. If this needed to run continuously in
production, the natural seam is a k8s CronJob (see /k8s/), not something to
build here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from bankbrain.legacycore.data import CSV_PATH

FEATURES = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "at_risk.jsonl"


def score_and_write(top_n: int = 25, output_path: Path = OUTPUT_PATH) -> Path:
    df = pd.read_csv(CSV_PATH)
    model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
    model.fit(df[FEATURES], df["Exited"])
    df["churn_probability"] = model.predict_proba(df[FEATURES])[:, 1]

    # Only customers still worth retaining: active members with a real
    # balance -- mirrors LegacyCore's own retention_block_reason() rules
    # (legacycore/data.py), so every row this produces is one the
    # apply_retention_offer capability can actually act on.
    eligible = df[(df.IsActiveMember == 1) & (df.Balance > 0) & (df.NumOfProducts < 4)]
    top = eligible.sort_values("churn_probability", ascending=False).head(top_n)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for _, row in top.iterrows():
            f.write(
                json.dumps(
                    {
                        "customer_id": int(row.CustomerId),
                        "geography": row.Geography,
                        "churn_probability": round(float(row.churn_probability), 4),
                        "balance": round(float(row.Balance), 2),
                        "num_products": int(row.NumOfProducts),
                    }
                )
                + "\n"
            )
    return output_path
