"""Input data for NODE-TC.

NODE-TC needs, for each individual, the observation times and the values of the D variables at those times
(missing values as NaN). The estimator addresses individuals by an internal index 0..N-1. LongitudinalDataset
builds this input from a long table (one row per individual, time, variable and value) and keeps the
original IDs, so that results can be exported with them.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class LongitudinalDataset(Dataset):
    """Irregular, asynchronous multivariate trajectories of N individuals.

    Individual i (i = 0..N-1) has the original ID ``original_ids[i]``, observation times ``times[i]`` (n_i,)
    and values ``values[i]`` (n_i x D), with NaN where a variable was not measured at that time.
    Items are dictionaries with keys ``id`` (the internal index i), ``t`` and ``x``, as expected by
    :meth:`node_tc.NODETrajectoryCluster.fit`.

    Use :meth:`from_long` to build a dataset from a long table.
    """

    def __init__(
        self,
        original_ids: Sequence,
        times: Sequence[np.ndarray],
        values: Sequence[np.ndarray],
        variables: Sequence[str],
        means: np.ndarray | None = None,
        stds: np.ndarray | None = None,
    ) -> None:
        if not (len(original_ids) == len(times) == len(values)):
            raise ValueError("original_ids, times and values must have the same length")
        if len(pd.unique(pd.Series(list(original_ids)))) != len(original_ids):
            raise ValueError("original_ids contains duplicates")
        self.original_ids = np.asarray(original_ids)
        self.variables = list(variables)
        self.times = [np.asarray(t, dtype=float) for t in times]
        self.values = [np.asarray(x, dtype=float) for x in values]
        for oid, t, x in zip(self.original_ids, self.times, self.values):
            if x.ndim != 2 or x.shape != (len(t), len(self.variables)):
                raise ValueError(f"individual {oid}: values must have shape (len(times), {len(self.variables)})")
            if len(t) == 0:
                raise ValueError(f"individual {oid} has no observations")
            if not np.all(np.isfinite(t)):
                raise ValueError(f"individual {oid}: observation times must be finite numbers")
            if np.any(np.diff(t) <= 0):
                raise ValueError(f"individual {oid}: observation times must be strictly increasing")
        self.time_origin = min(t[0] for t in self.times)
        self.means = means
        self.stds = stds

    @classmethod
    def from_long(
        cls,
        df: pd.DataFrame,
        id_col: str = "id",
        time_col: str = "time",
        variable_col: str = "variable",
        value_col: str = "value",
        variables: Sequence[str] | None = None,
        standardize: bool = True,
    ) -> "LongitudinalDataset":
        """Build a dataset from a long table with one row per measurement.

        Args:
            df: table with columns for the individual ID, the observation time (numeric, e.g. days or months
                since baseline), the variable name and the measured value.
            id_col, time_col, variable_col, value_col: column names.
            variables: variables to use, in this order; by default all variables in the table, sorted by name.
            standardize: z-score each variable with its mean and standard deviation over all measurements
                (stored in ``means`` and ``stds``).

        Missing keys and individuals without usable values raise ValueError. Missing measurements are omitted. Several values of the same variable at the same
        time for one individual are averaged. Individuals are ordered by original ID.
        """
        missing = [c for c in (id_col, time_col, variable_col, value_col) if c not in df.columns]
        if missing:
            raise ValueError(f"columns not found: {missing}")
        d = df[[id_col, time_col, variable_col, value_col]].copy()
        d.columns = ["id", "time", "variable", "value"]
        if not pd.api.types.is_numeric_dtype(d["time"]):
            raise TypeError(f"column '{time_col}' must be numeric (convert dates to time since baseline first)")
        if d[["id", "time", "variable"]].isna().any().any() or not np.isfinite(d["time"]).all():
            raise ValueError("Require nonmissing IDs, finite times and variable names")
        expected = d["id"].nunique()
        d["value"] = pd.to_numeric(d["value"], errors="raise")
        if np.isinf(d["value"]).any():
            raise ValueError("Infinite measurement")
        d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["id", "time", "value"])
        if variables is None:
            variables = sorted(d["variable"].astype(str).unique())
        variables = list(variables)
        d["variable"] = d["variable"].astype(str)
        d = d[d["variable"].isin(variables)]
        if d.empty:
            raise ValueError("no measurements left after removing missing values")

        if d["id"].nunique() != expected:
            raise ValueError("At least one ID has no usable measurements")
        if len(set(variables)) != len(variables) or set(variables) != set(d["variable"]):
            raise ValueError("Require distinct variables with measurements")
        d = d.groupby(["id", "time", "variable"], observed=True, as_index=False)["value"].mean()
        means = stds = None
        if standardize:
            stats = d.groupby("variable")["value"].agg(["mean", "std"]).reindex(variables)
            means = stats["mean"].to_numpy(dtype=float)
            stds = stats["std"].fillna(1.0).replace(0.0, 1.0).to_numpy(dtype=float)
            d["value"] = (d["value"] - d["variable"].map(dict(zip(variables, means)))) / d["variable"].map(
                dict(zip(variables, stds))
            )

        wide = d.pivot_table(index=["id", "time"], columns="variable", values="value", aggfunc="mean")
        wide = wide.reindex(columns=variables).sort_index()
        ids, times, values = [], [], []
        for oid, g in wide.groupby(level="id", sort=True):
            ids.append(oid)
            times.append(g.index.get_level_values("time").to_numpy(dtype=float))
            values.append(g.to_numpy(dtype=float))
        return cls(ids, times, values, variables, means=means, stds=stds)

    def __len__(self) -> int:
        return len(self.original_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        return {
            "id": int(index),
            "time_origin": self.time_origin,
            "t": torch.tensor(self.times[index], dtype=torch.float32),
            "x": torch.tensor(self.values[index], dtype=torch.float32),
        }

    def __repr__(self) -> str:
        n_obs = sum(len(t) for t in self.times)
        return (
            f"LongitudinalDataset(individuals={len(self)}, variables={len(self.variables)}, "
            f"observation_times={n_obs})"
        )

    def results_frame(self, responsibilities: np.ndarray, id_name: str = "id") -> pd.DataFrame:
        """One row per individual: original ID, cluster (0-based, largest weight) and the K weights."""
        responsibilities = np.asarray(responsibilities)
        if responsibilities.ndim != 2 or not np.isfinite(responsibilities).all() or (responsibilities < 0).any() or not np.allclose(responsibilities.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Expected finite nonnegative N x K weights with each row summing to one")
        if responsibilities.shape[0] != len(self):
            raise ValueError(
                f"responsibilities has {responsibilities.shape[0]} rows, the dataset has {len(self)} individuals"
            )
        out = pd.DataFrame(
            responsibilities, columns=[f"weight_{k}" for k in range(responsibilities.shape[1])]
        )
        out.insert(0, "cluster", responsibilities.argmax(axis=1))
        out.insert(0, id_name, self.original_ids)
        return out
