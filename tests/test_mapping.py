import numpy as np
import pandas as pd
import pytest
from node_tc import NODETrajectoryCluster, LongitudinalDataset
from pathlib import Path

def cohort():
    return pd.read_csv(Path(__file__).parents[1] / "examples/followup.csv", dtype={"id": str})

@pytest.mark.parametrize("bad", [101, -1, 1, 0.1, "0", True, None])
def test_bad_ids(bad):
    data = list(LongitudinalDataset.from_long(cohort()))
    data[0]["id"] = bad
    with pytest.raises(ValueError):
        NODETrajectoryCluster(num_clusters=3, device="cpu").fit(data)

def test_mapping(tmp_path):
    table = cohort()
    d = LongitudinalDataset.from_long(table)
    shuffled = LongitudinalDataset.from_long(table.sample(frac=1, random_state=8))
    assert list(d.original_ids) == list(shuffled.original_ids)
    model = NODETrajectoryCluster(num_clusters=3, num_epochs=2, device="cpu", seed=1)
    model.fit(d)
    ref = d.results_frame(model.responsibilities_)
    assert ref.id.is_unique and set(ref.id) == set(table.id)
    model.save_model(tmp_path / "model.pt")
    loaded = NODETrajectoryCluster.load_model(tmp_path / "model.pt", device="cpu")
    probs = loaded.predict_proba(list(shuffled)[::-1])
    np.testing.assert_allclose(probs, model.responsibilities_, atol=1e-5)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    for i in range(len(d)):
        one = shuffled[i]
        one["id"] = 0
        np.testing.assert_allclose(loaded.predict_proba([one])[0], probs[i], atol=2e-4)
