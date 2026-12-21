"""Frozen ConceptGraphs experiment for PORTER Figure 2."""

SCENES = ("apartment", "cubicle", "office")
SPACE = "open_clip:ViT-H-14:laion2b_s32b_b79k"
POLICIES = (
    "random",
    "largest_first",
    "clip_per_byte",
    "dense_requirement_clip_per_byte",
    "porter_dynamic",
)
CHECKPOINTS = (0.50, 0.60, 0.75, 0.85, 0.95)
