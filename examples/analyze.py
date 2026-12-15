from pathlib import Path
import numpy as np
import pandas as pd
from node_tc import LongitudinalDataset, NODETrajectoryCluster

def analyze(source, target):
    if Path(target).exists():
        raise FileExistsError("Choose a new output directory")
    frame = pd.read_csv(source, dtype={"id": "string"}, keep_default_na=False,
                        na_values={"value": ["", "NaN", "NA"]})
    required = ["id", "time", "variable", "value"]
    if not set(required).issubset(frame.columns):
        raise ValueError("Expected id, time, variable, value")
    for c in ["id", "variable"]:
        text = frame[c].astype("string")
        if text.isna().any() or text.str.strip().eq("").any() or (text != text.str.strip()).any():
            raise ValueError("Missing key or surrounding whitespace in ID or variable")
    for c in ["time", "value"]:
        numeric = pd.to_numeric(frame[c], errors="coerce")
        if (numeric.isna() & frame[c].notna()).any() or np.isinf(numeric).any():
            raise ValueError(f"Invalid numeric field: {c}")
        frame[c] = numeric
    if frame.time.isna().any():
        raise ValueError("Missing time")
    if frame.duplicated(required[:3]).any():
        raise ValueError("Resolve duplicate measurements before fitting")
    if frame.id.nunique() < 3:
        raise ValueError("Need at least three distinct IDs")
    data = LongitudinalDataset.from_long(frame)
    mapping = pd.DataFrame({"internal_id": range(len(data)), "id": data.original_ids})
    model = NODETrajectoryCluster(num_clusters=3, num_epochs=2, device="cpu", seed=4)
    model.fit(data)
    result = data.results_frame(model.responsibilities_)
    weights = result[["weight_0", "weight_1", "weight_2"]].to_numpy()
    if not result.id.is_unique or set(result.id) != set(frame.id):
        raise ValueError("ID mismatch")
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(result.cluster, weights.argmax(axis=1))
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    mapping.to_csv(target / "id_map.csv", index=False)
    result.to_csv(target / "clusters.csv", index=False)
    saved = pd.read_csv(target / "clusters.csv", dtype={"id": "string"}, keep_default_na=False)
    saved_map = pd.read_csv(target / "id_map.csv", dtype={"id": "string"}, keep_default_na=False)
    if not saved.id.is_unique or set(saved.id) != set(frame.id):
        raise ValueError("Saved IDs do not match the source")
    if saved_map.id.tolist() != saved.id.tolist() or saved_map.internal_id.tolist() != list(range(len(data))):
        raise ValueError("Invalid saved ID map")
    w = saved[["weight_0", "weight_1", "weight_2"]].to_numpy()
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid weights")
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(w.argmax(1), saved.cluster)
    np.testing.assert_allclose(w, weights, atol=1e-7)
    counts = np.bincount(saved.cluster, minlength=3)
    print("Group sizes:", counts.tolist())
    if (counts == 0).any():
        print("Warning: at least one group has no maximum-weight assignments.")
    print(f"Verified {len(saved)} IDs. Maximum weight sum error: {abs(w.sum(1)-1).max():.3g}")
    return model, data

if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description="Three-group synthetic follow-up demo (two epochs)")
    cli.add_argument("source", help="CSV containing id,time,variable,value")
    cli.add_argument("target", help="New directory for clusters.csv and id_map.csv")
    args = cli.parse_args()
    analyze(args.source, args.target)
