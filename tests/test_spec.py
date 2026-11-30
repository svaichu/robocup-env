"""Workpiece data and task parameters: need no engine."""

import pytest

from sml_env import spec
from sml_env.params import SmlParams
from robotenv.errors import ConfigError


def test_products_follow_object_ids():
    # the product id is the build sequence bottom to top
    for pid, (_, layers) in spec.PRODUCTS.items():
        assert int("".join(str(m) for layer in layers for m in layer)) == pid
    assert spec.product_bricks(711) == [(7, 0), (1, 1), (1, 1)]


def test_product_slots_have_a_single_bottom_brick():
    for pid in spec.PRODUCTS:
        slots = spec.product_slots(pid)
        assert [s for s in slots if s[1] == 0] == [slots[0]] and slots[0][2] == 0.0
    assert spec.product_slots(711)[1:] == [(1, 1, -spec.LAYER_DX), (1, 1, spec.LAYER_DX)]
    with pytest.raises(ValueError):
        spec.product_slots(99)


def test_params_validate_and_round_trip():
    p = SmlParams("duplo_build", 711, brick_model="plastic")
    assert SmlParams.from_dict(p.to_dict()) == p
    for bad in ({"name": "warehouse"}, {"product": 99}, {"brick_model": "x"}, {"brick_jitter": 0.02}):
        with pytest.raises(ConfigError):
            SmlParams(**bad)
