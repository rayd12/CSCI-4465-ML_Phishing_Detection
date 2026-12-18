import argparse
import csv
from urllib.parse import urlsplit

import joblib
from threadpoolctl import threadpool_limits

from study_data import address_features, DATA, DomainRules, ROOT, URL_FEATURES


def classify(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a different file for output.")
    bundle = joblib.load(ROOT / "model" / "url_screen.joblib")
    if bundle["features"] != URL_FEATURES:
        raise ValueError("Model and feature definitions differ.")
    rules = DomainRules(DATA / "public_suffix_list.dat")
    with source.open(encoding="utf-8-sig", newline="") as reader:
        records = csv.DictReader(reader)
        if not records.fieldnames or "URL" not in records.fieldnames:
            raise ValueError("The input needs a column named URL.")
        rows, valid_ids, features = [], [], []
        for record in records:
            url = (record.get("URL") or "").strip()
            rows.append({"URL": url, "decision": "invalid input"})
            try:
                parts = urlsplit(url)
                if parts.scheme.lower() not in {"https", "http"} or not parts.hostname or any(c.isspace() for c in url):
                    continue
                values, _, _ = address_features(url, rules)
            except ValueError:
                continue
            valid_ids.append(len(rows) - 1)
            features.append(values)
    if features:
        with threadpool_limits(limits=2):
            scores = bundle["classifier"].decision_function(features)
        for i, score in zip(valid_ids, scores):
            rows[i]["decision"] = "review" if score >= bundle["threshold"] else "no alert"
    with destination.open("w", encoding="utf-8", newline="") as writer:
        table = csv.DictWriter(writer, fieldnames=["URL", "decision"])
        table.writeheader()
        table.writerows(rows)
    return len(rows)

if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Wrote {classify(args.source, args.destination)} screening decisions.")
