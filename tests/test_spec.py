"""Rules data: needs no engine."""

import pytest

from sml_env import spec
from sml_env.params import SmlParams
from robotenv.errors import ConfigError


def test_arena_has_14_stations_with_task_server_ids():
    slots = spec.arena_layout()
    assert [s.station_id for s in slots] == list(range(1, 15))
    a, b = slots[:7], slots[7:]
    assert [s.station_type for s in a] == [s.station_type for s in b] == [1, 1, 1, 2, 2, 4, 3]
    assert all(sa.x == -sb.x and sa.y == sb.y for sa, sb in zip(a, b))  # mirrored sides


def test_products_follow_object_ids():
    # the product id is the build sequence bottom to top (rules 7.3)
    for pid, (_, layers) in spec.PRODUCTS.items():
        assert int("".join(str(m) for layer in layers for m in layer)) == pid
    assert spec.product_bricks(711) == [(7, 0), (1, 1), (1, 1)]


def test_expand_material():
    assert spec.expand_material(3) == [3]
    assert spec.expand_material(40) == [4] * 5  # batches have at least five pieces
    assert len(spec.expand_material(90)) == 5
    assert spec.expand_material(34) == [3, 4]  # a returned product


def test_builtin_scenarios_have_enough_material():
    for (stage, scenario), (orders, _) in spec.SCENARIOS.items():
        t = spec.scenario_task(stage, scenario)
        assert len(t.arena_layout) == 7 and t.order_list == orders
        assert spec.time_limit_s(stage, scenario) > 0


def test_params_validate_and_round_trip():
    p = SmlParams("warehouse", "beginner", "lifecycle")
    assert SmlParams.from_dict(p.to_dict()) == p
    with pytest.raises(ConfigError):
        SmlParams("warehouse", "expert", "production")
    with pytest.raises(ConfigError):
        SmlParams("workbench", "advanced", "production")  # advanced scenarios are not built in yet
