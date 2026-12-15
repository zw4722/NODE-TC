# From a long table to subject-level results

```{raw} html
<p><a href="_static/followup-demo.zip" download>Download the synthetic CSV and Python script together</a></p>
```

Extract followup.csv and analyze.py into an empty folder. A source checkout includes both under `examples/`. Install version 1.1 using [Quick start](quickstart.md).

## Check the table

Each row is one measurement. The example has 18 people and two markers measured on different days. Rows are shuffled. Keep identifiers as text to preserve leading zeros.

```python
import pandas as pd
from node_tc import LongitudinalDataset
df = pd.read_csv("followup.csv", dtype={"id": "string"}, keep_default_na=False, na_values={"value": ["", "NaN", "NA"]})
print(df.sort_values(["id", "time"]).head())
print(df.groupby("id").size().describe())
assert not df.duplicated(["id", "time", "variable"]).any()
data = LongitudinalDataset.from_long(df)
print(data.variables, data.original_ids[:3])
print(data.times[0], data.values[0])
```

Use elapsed time from a common reference event in consistent units. Measurements taken at the same time share a row. An unmeasured marker stays NaN. A and B alternate in the example. No interpolation is needed. The dataset's earliest time is the shared integration origin.

Resolve duplicate measurements before using the example script. The lower-level constructor averages repeated triples. It standardizes each marker across observed measurements and stores means and standard deviations. Investigate any person without usable measurements. For held-out analyses learn scaling only on training data and reuse its marker order, scaling and time origin.

## Fit and export

Run the downloaded script in that folder with a new output directory:

```bash
python analyze.py followup.csv tutorial-output
```

The script uses CPU, seed 4 and two demonstration epochs. To inspect the model interactively, continue the previous Python session:

```python
from node_tc import NODETrajectoryCluster
model = NODETrajectoryCluster(num_clusters=3, num_epochs=2, device="cpu", seed=4)
model.fit(data)
out = data.results_frame(model.responsibilities_)
print(out.head())
```

The script saves `id_map.csv` linking internal indices to source IDs. Each person has one row in `clusters.csv`. Check the saved results:

```python
import numpy as np
out = pd.read_csv("tutorial-output/clusters.csv", dtype={"id": "string"}, keep_default_na=False)
assert out.id.is_unique and set(out.id) == set(df.id)
w = out[["weight_0", "weight_1", "weight_2"]].to_numpy()
assert np.isfinite(w).all() and (w >= 0).all()
np.testing.assert_allclose(w.sum(1), 1, atol=1e-5)
np.testing.assert_array_equal(w.argmax(1), out.cluster)
```

Repeat with shuffled rows and compare after sorting by ID. Keep real tables, mappings and predictions outside the repository. Select training duration and K using stability and validation analyses before interpreting a real cohort.

The synthetic tutorial uses seed 4 to illustrate three nonempty groups. Different seeds can yield empty groups after two epochs. Do not select seeds to force a preferred result in real analyses.
