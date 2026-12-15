# Python API

## LongitudinalDataset.from_long

`LongitudinalDataset.from_long(df, id_col="id", time_col="time", variable_col="variable", value_col="value", variables=None, standardize=True)` takes a pandas DataFrame. Pass variables in the desired column order. Each subject has a unique nonempty ID and may have multiple visits. Missing measurements are omitted. Unobserved cells at retained visits are NaN. Original IDs are sorted and kept in `original_ids`. See the [tutorial](tutorial.md).

## NODETrajectoryCluster

| Argument | Meaning |
|---|---|
| num_clusters | Required number of groups K |
| num_epochs, batch_size | Epochs (20) and people per batch (64) |
| learning_rate | Adam learning rate, 0.001 |
| latent_dim | Defaults to max(D // 2, 2) for D markers |
| hidden_dim, num_layers | Width (64) and depth (2) of the vector field network |
| temp_start, temp_end | Assignment temperature, 5 to 1 |
| device, seed | Select cpu explicitly on CPU machines. Seed controls initialization and loader shuffling. |
| checkpoint | min_loss retains the lowest training loss, last keeps the final epoch |

`model.fit(dataset)` updates the estimator in place. A custom dataset returns one item per individual with an integer id, sorted unique float time tensor t of length n, and float tensor x of shape (n, D). Use NaN for unmeasured entries. Internal IDs must form a permutation of 0 through N−1. Call `node_tc.check_ids(dataset)` to validate. Supply a common time_origin field for a shared integration start across batches. Without static covariates the model learns a shared initial state. Passing static_vars_key enables the first-observation encoder with static inputs.

## Weights and persistence

`responsibilities_` has shape (N, K), indexed by internal ID. `history_` records epoch metrics. `predict_proba(dataset)` computes weights with fitted parameters. Continue the tutorial:

```python
model.save_history("history.csv")
model.save_model("model.pt")
restored = NODETrajectoryCluster.load_model("model.pt", device="cpu")
weights = restored.predict_proba(data)
out = data.results_frame(weights)
```

Load only trusted checkpoints. Store the ID map, time origin, scaling, variable order and history separately. A restored estimator needs a dataset for prediction. Supply custom keys again to predict_proba.
