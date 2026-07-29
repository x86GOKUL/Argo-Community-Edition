"""The group registry.

A **group** is whatever unit you learn: a class, a state, a device, a fault
mode. The learner does not care what a group *means* -- it fits prototypes over
the samples you assign to one and routes queries to the nearest. All it needs is
a stable identity.

That identity is an integer id, assigned in the order groups are first seen and
never reused. The name you passed is a label on top of it. This split matters
for one reason: the prototype bank is indexed by id, so ids must survive a
`save`/`load` untouched, while names are free to be assigned, corrected, or
attached long after the fact.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterator
from typing import Any

from .errors import CapacityError, TargetError

__all__ = ["GroupRegistry"]


class GroupRegistry:
    """Bidirectional map between group names and their stable integer ids.

    ::

        reg = GroupRegistry(capacity=100)
        gid = reg.add("forklift")     # 0
        reg.id_of("forklift")         # 0
        reg.name_of(0)                # 'forklift'
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = int(capacity)
        self._to_id: dict[Hashable, int] = {}
        self._to_name: list[Hashable] = []

    # -- size ----------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._to_name)

    def __contains__(self, name: object) -> bool:
        return name in self._to_id

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._to_name)

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def names(self) -> list[Hashable]:
        """Group names in id order, so `names[i]` is the name of group `i`."""
        return list(self._to_name)

    # -- lookup --------------------------------------------------------------
    def add(self, name: Hashable) -> int:
        """Return the id of `name`, assigning a fresh one if it is new."""
        existing = self._to_id.get(name)
        if existing is not None:
            return existing
        if len(self._to_name) >= self._capacity:
            raise CapacityError(
                f"group_capacity is {self._capacity} and all of it is used; "
                f"cannot add {name!r}. Raise group_capacity on the config.")
        gid = len(self._to_name)
        self._to_id[name] = gid
        self._to_name.append(name)
        return gid

    def id_of(self, name: Hashable) -> int:
        try:
            return self._to_id[name]
        except KeyError:
            raise TargetError(
                f"unknown group {name!r}; known groups: "
                f"{self._to_name[:8]}{' ...' if len(self._to_name) > 8 else ''}"
            ) from None

    def name_of(self, gid: int) -> Hashable:
        if not 0 <= gid < len(self._to_name):
            raise TargetError(
                f"group id {gid} out of range (0..{len(self._to_name) - 1})")
        return self._to_name[gid]

    def rename(self, gid: int, name: Hashable) -> None:
        """Attach or correct the name of an existing group. The id does not move.

        Useful when groups arrive before anyone has decided what to call them --
        learn now, name later, and the weights stay indexed by the same id
        throughout.
        """
        if not 0 <= gid < len(self._to_name):
            raise TargetError(f"group id {gid} out of range")
        if name in self._to_id and self._to_id[name] != gid:
            raise TargetError(f"name {name!r} already belongs to group "
                              f"{self._to_id[name]}")
        del self._to_id[self._to_name[gid]]
        self._to_name[gid] = name
        self._to_id[name] = gid

    # -- serialisation -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"capacity": self._capacity, "names": list(self._to_name)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GroupRegistry:
        reg = cls(capacity=int(d["capacity"]))
        for name in d["names"]:
            reg.add(name)
        return reg
