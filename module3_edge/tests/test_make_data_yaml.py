# tests/test_make_data_yaml.py
# Module 3 – pico_data.yaml writer.

from __future__ import annotations

from pathlib import Path

from edge_training.classes import EDGE_CLASSES
from edge_training.make_data_yaml import data_yaml_text, write_data_yaml


def test_yaml_content(tmp_path):
    text = data_yaml_text(Path("D:/data"))
    lines = text.splitlines()
    assert "path: D:/data" in lines
    assert "train: yolo_coco2014_edge49/images/train" in lines
    assert "val: yolo_val2017_edge49/images/val" in lines
    assert "nc: 49" in lines
    assert "  0: person" in lines and "  48: toothbrush" in lines
    assert sum(1 for line in lines if line.startswith("  ")) == len(EDGE_CLASSES)


def test_written_yaml_parses_with_ultralytics_loader(tmp_path):
    from ultralytics.utils import YAML

    out = write_data_yaml(tmp_path / "d.yaml", tmp_path)
    data = YAML.load(out)
    assert data["nc"] == 49 and data["names"][36] == "cell phone"
