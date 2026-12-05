"""Convenience import for the batch interface.

The implementation lives in :mod:`b2_data.batch`; this module exists so a
training script can simply do::

    from data import get_batch
"""

from b2_data.batch import get_batch

__all__ = ["get_batch"]
