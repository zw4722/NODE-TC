# Quick start

## Install

```{raw} html
<p><a href="_static/node_tc-1.1.0-py3-none-any.whl" download>Download NODE-TC 1.1.0 for Python 3</a></p>
```

Use Python 3.12 or newer in a fresh environment with Git installed. Python 3.12 is the tested version.

```bash
python -m pip install git+https://github.com/zw4722/NODE-TC.git
```

Alternatively, download the [wheel](https://zw4722.github.io/NODE-TC/_static/node_tc-1.1.0-py3-none-any.whl) and run `python -m pip install node_tc-1.1.0-py3-none-any.whl` from the download folder. Both methods install the Python library and its runtime dependencies. For the paper workflows, clone the full repository.

Check the installed version with `python -c "from importlib.metadata import version; print(version('node-tc'))"`.

## First fit on CPU

Run this in Python from any directory. The simulator creates the data in memory.

```python
from node_tc import NODETrajectoryCluster
from node_tc.simulate.tipping import simulate

data, _ = simulate(num_patients=60, num_clusters=2, obs_dim=3, seed=1)
model = NODETrajectoryCluster(num_clusters=2, num_epochs=2, device="cpu", seed=1)
model.fit(data)
weights = model.responsibilities_
print(weights[:5])
print(weights.argmax(axis=1)[:5])
```

Example output from 1.1.0 (Python 3.12, CPU, two OpenMP threads; progress messages omitted):

```text
[[0.44937217 0.5506285 ]
 [0.45732543 0.5426732 ]
 [0.44770303 0.5522978 ]
 [0.4878782  0.51212156]
 [0.19248748 0.80751413]]
[1 1 1 1 1]
```

Each row gives one person's weights for groups 0 and 1. The first five people have more weight in group 1. Two epochs demonstrate the workflow only. Cluster numbers are arbitrary. Numerical results can vary by version, device and thread settings. Inspect training loss with `print(model.history_[["epoch", "loss"]])`.

Continue with the [long-table tutorial](tutorial.md).
