"""Workpieces of the Material Flow arena as plain data: Duplo brick sizes, colours and the products built from them.
No third-party imports.

Brick and product numbering follows the SML 2026 rules ("Embodied Autonomous Intelligence Workshop V2.0", Fig. 7, 10): raw
materials 1-8 (1-4 are 2x2 bricks in red / green / blue / yellow, 5-8 the 2x4 ones) and products named by their build sequence.
"""

from __future__ import annotations

DUPLO_H = 0.0192  # m, layer pitch (studs sit inside the brick above)
DUPLO_W = 0.0318  # m
DUPLO_L2 = 0.0318  # m, 2x2 brick length (hollow outer size, stud pitch 16 mm; see bricks.py)
DUPLO_L4 = 0.0638  # m, 4x2 brick length
LAYER_DX = 0.016  # m, offset of each brick of a two-brick layer from the centre line (one stud pitch)

COLORS = {1: "red", 2: "green", 3: "blue", 4: "yellow"}
RGBA = {"red": (0.85, 0.1, 0.1, 1), "green": (0.1, 0.55, 0.2, 1), "blue": (0.1, 0.35, 0.85, 1), "yellow": (0.95, 0.78, 0.1, 1)}


def brick_size(material_id: int) -> tuple[float, float, float]:
    """Full (x, y, z) size of raw material 1..8 (1-4 are 2x2, 5-8 are 2x4)."""
    if not 1 <= material_id <= 8:
        raise ValueError(f"raw material ids are 1..8, got {material_id}")
    return (DUPLO_L2 if material_id <= 4 else DUPLO_L4, DUPLO_W, DUPLO_H)


def brick_color(material_id: int) -> str:
    return COLORS[(material_id - 1) % 4 + 1]


# product id -> (name, layers bottom-to-top; each layer is a tuple of raw material ids)
PRODUCTS: dict[int, tuple[str, tuple[tuple[int, ...], ...]]] = {
    34: ("battery", ((3,), (4,))),
    13: ("magnet", ((1,), (3,))),
    81: ("e-stop", ((8,), (1,))),
    442: ("carrot", ((4,), (4,), (2,))),
    241: ("traffic_light", ((2,), (4,), (1,))),
    462: ("small_tree", ((4,), (6,), (2,))),
    711: ("hammer", ((7,), (1, 1))),
}


def product_bricks(product_id: int) -> list[tuple[int, int]]:
    """``[(raw material id, layer)]`` of a product, bottom to top."""
    if product_id not in PRODUCTS:
        raise ValueError(f"unknown product {product_id}; known: {sorted(PRODUCTS)}")
    return [(m, k) for k, layer in enumerate(PRODUCTS[product_id][1]) for m in layer]


def product_slots(product_id: int) -> list[tuple[int, int, float]]:
    """``[(raw material id, layer, dx)]``: where each brick of the assembled product sits relative to its layer-0 brick (x offset, m).
    A layer of two bricks puts them one stud pitch either side of the centre line; the bottom layer is a single brick."""
    out = []
    for k, layer in enumerate(PRODUCTS[product_id][1] if product_id in PRODUCTS else ()):
        for i, m in enumerate(layer):
            out.append((m, k, 0.0 if len(layer) == 1 else (-LAYER_DX if i == 0 else LAYER_DX)))
    if not out:
        raise ValueError(f"unknown product {product_id}; known: {sorted(PRODUCTS)}")
    return out
