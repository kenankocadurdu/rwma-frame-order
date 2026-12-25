"""medai plugin entry point: importing it registers the task, adapters and models."""

from rwma import models, task  # noqa: F401
from rwma.data import hmcqu, segrwma, synthetic  # noqa: F401
