"""NODE-TC: trajectory clustering of irregular, asynchronous multivariate data with cluster-specific neural ODEs."""
from importlib.metadata import PackageNotFoundError, version

from .data import LongitudinalDataset
from .estimator import NODETrajectoryCluster, check_ids

try:
    __version__ = version("node-tc")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "unknown"

__all__ = ["NODETrajectoryCluster", "LongitudinalDataset", "check_ids", "__version__"]
