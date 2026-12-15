# NODE-TC

[Documentation](https://zw4722.github.io/NODE-TC/) · [Tutorial](https://zw4722.github.io/NODE-TC/tutorial.html) · [API](https://zw4722.github.io/NODE-TC/api.html) · [Agent Skill](https://zw4722.github.io/NODE-TC/agent.html) · [Paper reproduction](https://zw4722.github.io/NODE-TC/paper.html)

NODE-TC groups people by how multiple measurements evolve over time. Each group has a neural ordinary differential equation for its latent trajectory. Different markers can be recorded on different days.

## Install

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

## Your own follow-up data

Start with four columns: a subject ID, numeric time since a common reference event, marker name and measured value. Keep IDs as strings to preserve leading zeros. Leave unmeasured entries as NaN or omit the corresponding rows.

**Internal IDs index the weight matrix.** Map IDs such as 101 and 205 to 0 and 1. Keep the map and restore source IDs when exporting. Passing raw nonconsecutive IDs can misassign results in older versions. Version 1.1 rejects invalid internal IDs. `LongitudinalDataset.from_long` builds the mapping and `data.results_frame(model.responsibilities_)` restores the original IDs.

[Follow the full tutorial](docs/tutorial.md) · [API and checkpoints](docs/api.md) · [Synthetic CSV](examples/followup.csv)

## Optional Agent Skill

[Download the standalone Skill](https://zw4722.github.io/NODE-TC/_static/node-tc-skill.zip) or copy the entire [node-tc Skill](skills/node-tc/SKILL.md) directory from the source archive, including scripts. From the target project root choose the command for your agent. Set SRC to the path of the extracted NODE-TC repository.

```bash
# Codex
mkdir -p .agents/skills
cp -R "$SRC/skills/node-tc" .agents/skills/
# Claude Code
mkdir -p .claude/skills
cp -R "$SRC/skills/node-tc" .claude/skills/
```

For the standalone Skill ZIP, extract its node-tc folder directly under the appropriate skills directory. Start a new session and try this prompt with the synthetic CSV:

> 我的随访表有 ID、时间、指标和数值四列，各人的随访时间不同。请用 NODE-TC 分成三组，生成 Python 脚本，按原始 ID 导出每个人的组别和三个归属权重。先在本地检查数据格式和编号，最后核对每人一行、ID 完整、权重和约为 1。使用 examples/followup.csv 模拟数据。

Keep patient records and ID maps local. Never attach real rows to an agent conversation.

## Documentation

Read the [quick start](docs/quickstart.md), [tutorial](docs/tutorial.md), [API reference](docs/api.md) and [paper guide](docs/paper.md). To build the site locally, install the documentation tools in a separate environment with `python -m pip install -r docs/requirements.txt`, then run `sphinx-build -W -b html docs _site` and open `_site/index.html`.

## Reproducing the paper

*Trajectory clustering of irregular and asynchronous multivariate longitudinal data using neural ordinary differential equations.*

Clone the repository to access the full analysis scripts and locked dependencies.

```bash
git clone https://github.com/zw4722/NODE-TC.git
cd NODE-TC
```

From the chosen root use Python 3.12 and [uv](https://docs.astral.sh/uv/). Version 1.1 includes the paper group by default during sync (DuckDB, hmmlearn, lifelines, PyArrow, PyMuPDF and tslearn).

```bash
uv sync --locked
source .venv/bin/activate  # Windows Git Bash: source .venv/Scripts/activate
bash examples/run_demo.sh
```

The paper demo uses the first observation encoder and 30 epochs. The two-epoch example above uses a shared initial state. Some comparisons require R and the packages below:

```r
install.packages(c("data.table", "fdapace", "funData", "MFPCA", "mclust", "gbmt", "lcmm", "survival"))
```

| Study | Run | Details |
|---|---|---|
| Simulation | `experiments/simulation/` (five steps) | [docs/simulation.md](docs/simulation.md) |
| MIMIC-IV | `bash experiments/mimic_iv/run_mimic_iv.sh` | [docs/mimic_iv.md](docs/mimic_iv.md) |
| Colorectal cancer | `bash experiments/colorectal_cancer/run_colorectal_cancer.sh` | [docs/colorectal_cancer.md](docs/colorectal_cancer.md) |
| Figures | `python figures/figure2.py` etc. | [docs/reproducibility.md](docs/reproducibility.md) |

Data go to `data/`, fits and analysis outputs to `results/`, figures to `results/figures/` (change the roots with
`NODE_TC_DATA` and `NODE_TC_RESULTS`). After a run, `uv run --with pytest pytest tests` checks the numbers reported
in the paper.

## Data availability

The simulated data are generated by the code in this repository. MIMIC-IV v3.1 is available to credentialed users from
PhysioNet (https://physionet.org/content/mimiciv/3.1/). The colorectal cancer data are held by Yunnan Cancer Hospital and
are not publicly available because of patient privacy; requests can be directed to the corresponding author (Zhenhui Li) and
require approval from the hospital ethics committee and a data use agreement. The colorectal
cancer tables use the column and variable names of the hospital records, listed with English names in
[docs/colorectal_cancer.md](docs/colorectal_cancer.md).

## Citation

See [CITATION.cff](CITATION.cff). The article reference will be added on publication.

## License

MIT (see [LICENSE](LICENSE)).
