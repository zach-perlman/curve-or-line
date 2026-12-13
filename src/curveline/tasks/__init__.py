"""Task modules (one per rung; tasks/base.py has the shared Item record and conventions).

REGISTRY: the two coherent-setting tasks of 2026-12-12 (task A failure_evidence, task B mcconf), by task name. Each has
build(params, seed), formats(item, names) (contract C1), prompt_arm(item, target, phrasing) and ARM_NOTES, as the
pipeline's task modules do; scripts/exp15_screen.py looks tasks up in pipeline.TASKS and then here (pipeline.TASKS
itself is the steering workstream's to extend).
"""

from curveline.tasks import failure_evidence, mcconf

REGISTRY = {failure_evidence.TASK: failure_evidence, mcconf.TASK: mcconf}
