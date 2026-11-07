# edge_training/classes.py
# ─────────────────────────────────────────────────────────────
# Module 3 – the 49-class set for pico-A and the edge profile (D-24).
#
# Rule: all 80 COCO classes minus vehicles (bicycle, car, motorcycle,
# airplane, bus, train, truck, boat), street objects (traffic light, fire
# hydrant, stop sign, parking meter, bench), farm/wild animals (bird,
# horse, sheep, cow, elephant, bear, zebra, giraffe) and outdoor sports
# (frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball
# glove, skateboard, surfboard, tennis racket).
#
# Order = class id.  Names are exact COCO category names.  This is the
# only place the list is written; import it everywhere else.
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

EDGE_CLASSES: tuple[str, ...] = (
    "person", "cat", "dog", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

# The 31 COCO classes removed by the rule above (for the test and the report).
EXCLUDED_COCO_CLASSES: tuple[str, ...] = (
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket",
)

CLASS_INDEX: dict[str, int] = {name: i for i, name in enumerate(EDGE_CLASSES)}
