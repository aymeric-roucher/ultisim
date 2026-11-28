"""Pack the 4 strictly disjoint real-hardware train/test splits into one compact gzipped JSON (~2 MB)
so Modal containers upload in < 1 s and all 3 simulators read identical bit-for-bit inputs.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from ultibench import (
    DATA,
    load_copper_rings_splits,
    load_mit_push_unsubsampled,
    load_real_ur12e_all,
)
from ultibench_v3 import load_real_elastomer_splits


def to_list(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_list(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_list(v) for v in obj]
    return obj


def main() -> None:
    mit_tr, mit_te = load_mit_push_unsubsampled()
    cr_tr, cr_te = load_copper_rings_splits()
    gr_tr, gr_te = load_real_ur12e_all()
    el_tr, el_te = load_real_elastomer_splits()

    pack = {
        "mit_push": {"train": to_list(mit_tr), "test": to_list(mit_te)},
        "copper_rings": {"train": to_list(cr_tr), "test": to_list(cr_te)},
        "ur12e_gripper": {"train": to_list(gr_tr), "test": to_list(gr_te)},
        "silicone_biaxial": {"train": to_list(el_tr), "test": to_list(el_te)},
    }
    out = DATA / "ultibench_v3_pack.json.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(pack, f)
    print(
        f"Packed {out} ({out.stat().st_size / 1e6:.2f} MB): "
        f"mit={len(mit_tr)}/{len(mit_te)}, cr={len(cr_tr)}/{len(cr_te)}, "
        f"gr={len(gr_tr)}/{len(gr_te)}, el={len(el_tr)}/{len(el_te)}"
    )


if __name__ == "__main__":
    main()
