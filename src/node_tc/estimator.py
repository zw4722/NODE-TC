from pathlib import Path

import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from matplotlib.figure import Figure

from .simulate.dataset import SimulatedDataset, SimulatedDatasetForTorch, SimuItem
from .model import NODETC
from .trainer import EMTrainer

logger = logging.getLogger(__name__)


def check_ids(dataset: Dataset, id_key: str = "id") -> None:
    """Raise ValueError unless the ids of the dataset are exactly 0..N-1 (in any order).

    The trainer stores the weights of individual i in row i, so other ids (e.g. original patient numbers such as
    101, 205) would assign weights to the wrong individual. Use LongitudinalDataset, or map the original IDs to
    0..N-1 and keep the mapping to export results.
    """
    n = len(dataset)  # type: ignore[arg-type]
    if not n:
        raise ValueError("dataset is empty")
    ids = []
    for i in range(n):
        try:
            v = dataset[i][id_key]
        except KeyError as exc:
            raise ValueError(f"Missing internal ID field {id_key!r} at row {i}") from exc
        if torch.is_tensor(v) and v.ndim == 0:
            v = v.item()
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"Internal ID at row {i} must be a scalar integer in 0..N-1")
        ids.append(int(v))
    if sorted(ids) != list(range(n)):
        dup = len(ids) - len(set(ids))
        bad = [v for v in ids if v < 0 or v >= n][:5]
        detail = []
        if dup:
            detail.append(f"{dup} repeated")
        if bad:
            detail.append(f"out of range, e.g. {bad}")
        raise ValueError(
            f"'{id_key}' must be the consecutive integers 0..{n - 1} (one per individual); found "
            f"{', '.join(detail) or 'a different set'}. Map original IDs to 0..N-1 and keep the mapping, "
            "or build the input with node_tc.LongitudinalDataset.from_long, which does this."
        )


class TrajectoryDatasetCollateFunc:
    def __init__(
        self,
        time_key: str = "t",
        obs_key: str = "x",
        id_key: str = "id",
        label_key: str | None = None,
        static_vars_key: str | None = None,
    ) -> None:
        self.time_key = time_key
        self.obs_key = obs_key
        self.label_key = label_key
        self.static_vars_key = static_vars_key
        self.id_key = id_key

    def __call__(self, batch: list[SimuItem]) -> dict[str, torch.Tensor]:
        obs_i = batch[0][self.obs_key]
        if not torch.is_tensor(obs_i):
            raise TypeError("observations must be torch tensors")

        for sample in batch:
            t_i = sample[self.time_key]
            if t_i.numel() > 1 and t_i.unique().numel() < t_i.numel():
                raise ValueError(
                    f"Repeated observation times for {self.id_key}={int(sample[self.id_key])}; "
                    "aggregate measurements taken at the same time before fitting."
                )
        # common time grid of the batch: union of the individual observation times
        times = [sample[self.time_key] for sample in batch]
        # A shared time origin prevents a later first visit from resetting the ODE in a different batch.
        if "time_origin" in batch[0]:
            times.append(times[0].new_tensor([batch[0]["time_origin"]]))
        t, _ = torch.cat(times).unique().sort()

        obs = torch.zeros((len(batch), len(t), obs_i.shape[1]), dtype=torch.float32)
        mask = torch.zeros((len(batch), len(t)), dtype=torch.float32)
        feature_mask = torch.zeros((len(batch), len(t), obs_i.shape[1]), dtype=torch.float32)

        for i, sample in enumerate(batch):
            t_i = sample[self.time_key]
            obs_i = sample[self.obs_key]
            ind = torch.searchsorted(t, t_i)
            if "x_mask" in sample:
                obs_mask_i = sample["x_mask"].to(dtype=torch.float32)
                obs_i = torch.nan_to_num(obs_i)
            else:
                obs_mask_i = torch.isfinite(obs_i).to(dtype=torch.float32)
                obs_i = torch.nan_to_num(obs_i)
            obs[i, ind, :] = obs_i
            mask[i, ind] = 1.0
            feature_mask[i, ind, :] = obs_mask_i

        res = {
            "t": t,
            "x": obs,
            "mask": mask,
            "feature_mask": feature_mask,
            "id": torch.tensor(
                [sample[self.id_key] for sample in batch], dtype=torch.long
            ),
        }

        if self.label_key is not None:
            if self.label_key not in batch[0]:
                raise ValueError(f"label_key '{self.label_key}' not found in batch[0]")
            res["y"] = torch.tensor(
                [sample[self.label_key] for sample in batch], dtype=torch.long
            )

        if self.static_vars_key is not None:
            if self.static_vars_key not in batch[0]:
                raise ValueError(f"static_vars_key '{self.static_vars_key}' not found in batch[0]")
            res["z"] = torch.stack(
                [sample[self.static_vars_key] for sample in batch], dim=0
            )

        return res


class NODETrajectoryCluster:
    def __init__(
        self,
        num_clusters: int,
        batch_size: int = 64,
        num_workers: int = 0,
        learning_rate: float = 1e-3,
        num_epochs: int = 20,
        # latent_dim is a separate argument; None uses the default set in fit()
        latent_dim: int | None = None,
        hidden_dim: int = 64,
        num_layers: int = 2,
        encoder_type: str = "mlp",
        l1_lambda: float = 1e-3,
        temp_start: float = 5.0,
        temp_end: float = 1.0,
        bn: bool = False,
        adjoint: bool = False,
        device: str | torch.device = "cuda",
        seed: int | None = None,
        update_nn_params_epochs_every_round: int = 1,
        checkpoint: str = "min_loss",
    ) -> None:
        """
        checkpoint: parameters kept after training. "min_loss" restores the epoch with the lowest training loss,
            "last" keeps the parameters of the final epoch. True labels, if given to fit(), are only used to
            record ARI and NMI in history_.
        """
        if checkpoint not in ("min_loss", "last"):
            raise ValueError("checkpoint must be 'min_loss' or 'last'")
        self.checkpoint = checkpoint
        self.num_clusters = num_clusters
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.encoder_type = encoder_type
        self.l1_lambda = l1_lambda
        self.temp_start = temp_start
        self.temp_end = temp_end
        self.bn = bn
        self.adjoint = adjoint
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.seed = seed
        self.update_nn_params_epochs_every_round = update_nn_params_epochs_every_round

        self.params_ = {
            "num_clusters": num_clusters,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "encoder_type": encoder_type,
            "l1_lambda": l1_lambda,
            "temp_start": temp_start,
            "temp_end": temp_end,
            "bn": bn,
            "adjoint": adjoint,
            "device": str(device),
            "seed": seed,
            "update_nn_params_epochs_every_round": update_nn_params_epochs_every_round,
            "checkpoint": checkpoint,
        }

        # model_ and trainer_ exist only after fit()
        self.model_: NODETC | None = None
        self.trainer_: EMTrainer | None = None

    def fit(
        self,
        dataset: Dataset | SimulatedDataset | SimulatedDatasetForTorch,
        time_key: str = "t",
        obs_key: str = "x",
        id_key: str = "id",
        label_key: str | None = None,
        static_vars_key: str | None = None,
    ) -> None:
        """Fit the model.

        dataset: items are dictionaries with observation times (time_key, shape n_i), values (obs_key,
            n_i x D, NaN where not measured) and an id (id_key). The ids must be 0..N-1; see check_ids.
        label_key: true labels, only used to record ARI and NMI in history_.
        static_vars_key: static covariates; if given, the initial state is computed from the first observation
            and the covariates, otherwise all individuals share one estimated initial state.

        After fitting, responsibilities_ (N x K) holds the cluster weights; row i belongs to id i.
        """

        if isinstance(dataset, SimulatedDataset):
            dataset = SimulatedDatasetForTorch(dataset)
        check_ids(dataset, id_key)
        self._keys = dict(time_key=time_key, obs_key=obs_key, id_key=id_key, static_vars_key=static_vars_key)

        collate_fn = TrajectoryDatasetCollateFunc(
            time_key=time_key,
            obs_key=obs_key,
            id_key=id_key,
            label_key=label_key,
            static_vars_key=static_vars_key,
        )
        generator = None
        if self.seed is not None:
            generator = torch.Generator()
            generator.manual_seed(self.seed)
            torch.manual_seed(self.seed)

        loader = DataLoader(
            dataset,  # type: ignore
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            generator=generator,
        )

        batch1 = next(iter(loader))
        obs_dim = batch1[obs_key].shape[-1]
        static_dim = 0 if static_vars_key is None else batch1[static_vars_key].shape[-1]

        # default latent_dim = max(obs_dim // 2, 2)
        # (set latent_dim explicitly to override; latent_dim = obs_dim gives the identity decoder)
        if self.latent_dim is not None:
            latent_dim = self.latent_dim
        else:
            latent_dim = max(obs_dim // 2, 2)
            logger.info(
                f"latent_dim not set, using obs_dim // 2 = {latent_dim} "
                f"(obs_dim={obs_dim})"
            )

        # store the obs_dim/latent_dim actually used in params_, for load_model
        self.params_["obs_dim"] = obs_dim
        self.params_["latent_dim_actual"] = latent_dim
        self.params_["static_dim"] = static_dim

        hiddens = [self.hidden_dim] * self.num_layers
        self.model_ = NODETC(
            obs_dim=obs_dim,
            latent_dim=latent_dim,
            static_dim=static_dim,
            num_clusters=self.num_clusters,
            hiddens=hiddens,
            bn=self.bn,
            adjoint=self.adjoint,
            init_state_encoder=static_dim > 0,
            encoder_type=self.encoder_type,
            l1_lambda=self.l1_lambda,
            activation=torch.nn.GELU,
            method="tsit5",
            options={
                "rtol": 1e-2,
                "atol": 1e-4,
            },
        )

        self.trainer_ = EMTrainer(
            model=self.model_,
            loader=loader,
            num_epochs=self.num_epochs,
            lr=self.learning_rate,
            device=self.device,
            update_nn_params_epochs_every_round=self.update_nn_params_epochs_every_round,
            temp_start=self.temp_start,
            temp_end=self.temp_end,
            checkpoint=self.checkpoint,
        )

        history = self.trainer_.train()
        self.history_ = pd.DataFrame.from_records(history)

        res_out = self.trainer_.e_step(loader)
        self.responsibilities_ = res_out["resp"].cpu().numpy()

    def predict_proba(
        self,
        dataset: Dataset | SimulatedDataset | SimulatedDatasetForTorch,
        time_key: str | None = None,
        obs_key: str | None = None,
        id_key: str | None = None,
        static_vars_key: str | None = None,
    ) -> np.ndarray:
        """Cluster weights (N x K) of the individuals in dataset under the fitted model; row i belongs to id i.

        The keys default to those used in fit(). The weights are computed as in the last E step of training
        (temperature temp_end), so for the training data they equal responsibilities_.
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() or load_model() before predict_proba().")
        fit_keys = getattr(self, "_keys", {})
        time_key = time_key or fit_keys.get("time_key", "t")
        obs_key = obs_key or fit_keys.get("obs_key", "x")
        id_key = id_key or fit_keys.get("id_key", "id")
        static_vars_key = static_vars_key or fit_keys.get("static_vars_key")

        if isinstance(dataset, SimulatedDataset):
            dataset = SimulatedDatasetForTorch(dataset)
        check_ids(dataset, id_key)
        collate_fn = TrajectoryDatasetCollateFunc(
            time_key=time_key, obs_key=obs_key, id_key=id_key, static_vars_key=static_vars_key
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, collate_fn=collate_fn)  # type: ignore
        model = self.model_
        model.eval()
        out = np.zeros((len(dataset), self.num_clusters))  # type: ignore[arg-type]
        with torch.no_grad():
            for batch in loader:
                batch = {
                    k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(self.device)
                    for k, v in batch.items()
                }
                llk = model.get_log_likelihoods(batch)
                logp = (llk + model.log_prior) / self.temp_end
                resp = torch.softmax(logp, dim=1)
                out[batch["id"].cpu().numpy()] = resp.cpu().numpy()
        return out

    def plot_vector_field(self) -> Figure:
        if self.trainer_ is None:
            raise RuntimeError("Call fit() before plot_vector_field().")
        return self.trainer_.plot_vector_field()

    def save_model(self, fn: str | Path) -> None:
        if self.model_ is None:
            raise RuntimeError("Call fit() before save_model().")
        res = {
            "model": self.model_.state_dict(),
            "params": self.params_,
        }
        torch.save(res, fn)

    @classmethod
    def load_model(
        cls,
        fn: str | Path,
        device: str | torch.device = "cuda",
        obs_dim: int | None = None,
        static_dim: int = 0,
    ) -> "NODETrajectoryCluster":
        """
        Rebuilds the NODETC module before loading the weights.
        obs_dim (and optionally static_dim) are needed to rebuild the NODETC structure.

        Args:
            fn: path of the model file
            device: device to load the model on
            obs_dim: observation dimension, as in training
            static_dim: static covariate dimension, default 0
        """
        res = torch.load(fn, map_location=device)
        params = res["params"]

        # keep only the __init__ arguments, not the runtime fields written by fit()
        init_keys = {"num_clusters","batch_size","num_workers","learning_rate","num_epochs",
                     "latent_dim","hidden_dim","num_layers","encoder_type","l1_lambda",
                     "bn","adjoint","seed","update_nn_params_epochs_every_round",
                     "temp_start","temp_end","checkpoint"}
        init_params = {k: v for k, v in params.items() if k in init_keys}
        estimator = cls(**init_params, device=device)

        # read obs_dim from params_ if stored, otherwise it must be passed
        if obs_dim is None:
            obs_dim = params.get("obs_dim")
        if obs_dim is None:
            raise ValueError(
                "obs_dim is required to reconstruct the model architecture. "
                "Pass the same obs_dim used during training."
            )
        if static_dim == 0:
            static_dim = params.get("static_dim", 0)

        latent_dim = params.get("latent_dim_actual") or params.get("latent_dim") or max(obs_dim // 2, 2)
        hiddens = [params.get("hidden_dim", 64)] * params.get("num_layers", 2)
        estimator.model_ = NODETC(
            obs_dim=obs_dim,
            latent_dim=latent_dim,
            static_dim=static_dim,
            num_clusters=params["num_clusters"],
            hiddens=hiddens,
            bn=params.get("bn", False),
            adjoint=params.get("adjoint", False),
            init_state_encoder=static_dim > 0,
            encoder_type=params.get("encoder_type", "mlp"),
            l1_lambda=params.get("l1_lambda", 1e-3),
            activation=torch.nn.GELU,
            method="tsit5",
            options={"rtol": 1e-2, "atol": 1e-4},
        )
        estimator.model_.load_state_dict(res["model"])
        estimator.model_.to(device)
        estimator.model_.eval()

        return estimator

    def save_history(self, fn: str | Path) -> None:
        if not hasattr(self, "history_"):
            raise RuntimeError("Call fit() before save_history().")
        self.history_.to_csv(fn)
 
