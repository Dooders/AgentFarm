"""Weak back-references from a part to the object that owns it."""

import weakref
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def weak_reference(owner: T | None) -> Callable[[], T | None]:
    """Return a callable that gives ``owner``, or ``None`` once it has been freed.

    An owner that points at a part which points straight back forms a reference
    cycle, and only a full garbage collection frees a cycle. Holding the back
    reference weakly lets the owner go as soon as nothing else uses it.

    ``None`` and plain stand-ins such as ``types.SimpleNamespace`` do not support
    weak references, so those are held normally.
    """
    try:
        return weakref.ref(owner)
    except TypeError:
        return lambda: owner
