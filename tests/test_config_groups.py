"""Configuration validation and the group registry."""
from __future__ import annotations

import pytest

from argo_community import (
    PRESETS,
    CapacityError,
    ConfigError,
    GroupRegistry,
    LearnerConfig,
    TargetError,
    preset,
)


@pytest.mark.parametrize("kwargs", [
    {"in_dim": 0},
    {"in_dim": -1},
    {"in_dim": 8, "protos": 0},
    {"in_dim": 8, "temperature": 0.0},
    {"in_dim": 8, "novelty_thresh": 1.5},
    {"in_dim": 8, "on_revisit": "sometimes"},
    {"in_dim": 8, "dtype": "float16"},
    {"in_dim": 8, "group_capacity": 0},
])
def test_bad_config_fails_at_construction(kwargs):
    with pytest.raises(ConfigError):
        LearnerConfig(**kwargs)


def test_in_dim_is_required():
    with pytest.raises(TypeError):
        LearnerConfig()


def test_config_round_trips():
    cfg = LearnerConfig(in_dim=64, protos=3, metadata={"a": 1})
    assert LearnerConfig.from_dict(cfg.to_dict()) == cfg


def test_from_dict_ignores_unknown_keys():
    """A bundle written by a later version should still open here."""
    d = LearnerConfig(in_dim=64).to_dict()
    d["a_field_from_the_future"] = True
    assert LearnerConfig.from_dict(d).in_dim == 64


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_builds(name):
    assert preset(name, in_dim=64).in_dim == 64


def test_unknown_preset_names_the_real_ones():
    with pytest.raises(ConfigError, match="available"):
        preset("turbo", in_dim=64)


def test_registry_assigns_ids_in_order():
    reg = GroupRegistry(capacity=10)
    assert [reg.add(n) for n in ("a", "b", "c")] == [0, 1, 2]
    assert reg.add("a") == 0                 # idempotent
    assert reg.names == ["a", "b", "c"]
    assert "b" in reg and len(reg) == 3


def test_registry_rename_keeps_the_id():
    reg = GroupRegistry(capacity=10)
    reg.add("provisional")
    reg.rename(0, "forklift")

    assert reg.id_of("forklift") == 0
    assert reg.name_of(0) == "forklift"
    with pytest.raises(TargetError):
        reg.id_of("provisional")


def test_registry_refuses_a_duplicate_name():
    reg = GroupRegistry(capacity=10)
    reg.add("a")
    reg.add("b")
    with pytest.raises(TargetError, match="already belongs"):
        reg.rename(1, "a")


def test_registry_capacity():
    reg = GroupRegistry(capacity=2)
    reg.add("a")
    reg.add("b")
    with pytest.raises(CapacityError, match="group_capacity"):
        reg.add("c")


def test_registry_round_trips():
    reg = GroupRegistry(capacity=5)
    for n in ("x", "y"):
        reg.add(n)
    back = GroupRegistry.from_dict(reg.to_dict())
    assert back.names == reg.names and back.capacity == reg.capacity


def test_unknown_group_error_is_helpful():
    reg = GroupRegistry(capacity=5)
    reg.add("known")
    with pytest.raises(TargetError, match="known groups"):
        reg.id_of("missing")
