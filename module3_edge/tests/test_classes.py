# tests/test_classes.py
# Module 3 – the 49-class list (D-24).

from __future__ import annotations

import json

import pytest

from edge_config.config import DATA_DIR
from edge_training.classes import CLASS_INDEX, EDGE_CLASSES, EXCLUDED_COCO_CLASSES

VAL_ANN = DATA_DIR / "raw" / "coco2017" / "annotations" / "instances_val2017.json"


def test_exactly_49_unique_names():
    assert len(EDGE_CLASSES) == 49
    assert len(set(EDGE_CLASSES)) == 49
    assert CLASS_INDEX["person"] == 0 and CLASS_INDEX["toothbrush"] == 48


def test_rule_partitions_the_80_coco_classes():
    assert len(EXCLUDED_COCO_CLASSES) == 31
    assert not set(EDGE_CLASSES) & set(EXCLUDED_COCO_CLASSES)


@pytest.mark.skipif(not VAL_ANN.is_file(), reason="COCO val2017 annotations not in DATA_DIR")
def test_names_exist_in_coco_categories_and_keep_coco_order():
    with open(VAL_ANN, encoding="utf-8") as f:
        coco_names = [c["name"] for c in json.load(f)["categories"]]
    assert set(EDGE_CLASSES) <= set(coco_names)
    assert set(EDGE_CLASSES) | set(EXCLUDED_COCO_CLASSES) == set(coco_names)
    assert list(EDGE_CLASSES) == [n for n in coco_names if n in set(EDGE_CLASSES)]
