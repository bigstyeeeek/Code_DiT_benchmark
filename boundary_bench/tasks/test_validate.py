"""Negative controls for release validation. No writes to the release directories."""
import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from . import validate as v
from .catalog import catalog, public


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks, cls.pairs = catalog()

    def test_release(self):
        v.validate_all()

    def test_json_reader(self):
        for raw in ('{"x":1,"x":2}', 'NaN', 'Infinity', '1e999'):
            with self.subTest(raw=raw), self.assertRaises(v.ValidationError):
                v.loads(raw)

    def test_mutated_tasks(self):
        for key, path, bad in [
            ("C1_01", "task_id", "C1_05"),
            ("C1_01", "video.frames", True),
            ("C1_01", "video.resolution", [480, 848]),
            ("C2_01", "turns.1.rubrics.0.dimension", "accuracy"),
            ("C2_01", "turns.1.rubrics.0.mandatory", 1),
            ("C2_01", "turns.1.rubrics.0.anchors.1", " "),
            ("C2_01", "turns.1.protected_invariants", []),
            ("C2_01", "turns.1.edit_success_conditions", []),
            ("C2_01", "axis_weights.edit_turn.precision", .99),
            ("B3_03", "turns.2.turn_id", 2),
            ("B3_03", "turns.2.constraints.-1.spec.reference_turns", [2]),
            ("B4_01", "physics_ref.theta_deg", 90),
            ("B4_01", "physics_ref.mu", .95),
            ("B4_01", "physics_ref.g", -1),
            ("B4_01", "physics_ref.slope", 30),
            ("B2_01", "turns.0.constraints.1.spec.points_px.0.0", 305),
            ("D1_01", "turns.0.rubrics.0.question", "Use a depth map?"),
            ("D2_01", "turns.0.instruction", "Use W4"),
            ("D3_01", "title", "Three.js"),
        ]:
            with self.subTest(path=path):
                task = deepcopy(self.tasks[key])
                parent = task
                *segments, last = path.split(".")
                for segment in segments:
                    parent = parent[int(segment) if isinstance(parent, list) else segment]
                parent[int(last) if isinstance(parent, list) else last] = bad
                with self.assertRaises(v.ValidationError):
                    v.validate_task(task)

    def test_missing_requirements(self):
        for field in ("rubrics", "constraints", "edit_success_conditions"):
            turn_task = deepcopy(self.tasks["C2_01"])
            turn = turn_task["turns"][1]
            if field == "rubrics":
                turn[field] = turn[field][:4]
            elif field == "constraints":
                turn[field] = [c for c in turn[field] if c["type"] != "preservation"]
            else:
                del turn[field]
            with self.subTest(field=field), self.assertRaises(v.ValidationError):
                v.validate_task(turn_task)

    def test_public_projection(self):
        file = Mock()
        key = "B3_01"
        for extra in ("rubrics", "hypothesis", "physics_ref", "constraints", "evaluation_split"):
            row = public(self.tasks[key])
            row["turns"][1][extra] = "private"
            file.read_text.return_value = json.dumps(row)
            with self.subTest(extra=extra), self.assertRaises(v.ValidationError):
                v.validate_manifest(file, self.tasks, [key])

    def test_cross_split_pair(self):
        tasks = deepcopy(self.tasks)
        tasks[self.pairs[0]["task_a"]]["evaluation_split"] = "dev_opt"
        with self.assertRaises(v.ValidationError):
            v.validate_pairs(tasks, self.pairs)

    def test_submission(self):
        record = dict(task_id="C1_01", turn_id=1, system_id="a", paradigm_tag="opaque",
                      video_path="example.mp4", compute_ledger=dict(dit_calls=0, dit_pixel_fraction=0,
                      frames_reused_from_prev_turn=0, code_exec_count=1, retry_count=0,
                      estimated_usd=.03, model_ids=[]))
        v.validate_submission(record)
        for name, bad in (("retry_count", False), ("dit_pixel_fraction", 2), ("estimated_usd", -1),
                          ("model_ids", [1]), ("frames_reused_from_prev_turn", 1)):
            item = deepcopy(record)
            item["compute_ledger"][name] = bad
            with self.subTest(name=name), self.assertRaises(v.ValidationError):
                v.validate_submission(item)

    def test_report(self):
        axes = dict(precision=0, presentation=0, temporal=0, seam=0, preservation=0)
        report = dict(task_id="C1_01", turn_id=1, precision_score=1, presentation_fitness=1,
                      photorealism_raw=0, graphic_clarity_raw=1, temporal_coherence=1,
                      seam_score=None, preservation_score=None, constraint_violations=[],
                      joint_score=1, joint_pass=True, track1_results=[],
                      vlm_judge=dict(judge_id="a", injection_suspected=False, ratings=[
                          dict(id=str(n), rating=2, evidence="frame 40") for n in range(6)]),
                      rsi_feedback=dict(bottleneck_axis="precision", score_sensitivity=axes,
                          axis_gaps=axes, failed_rubrics=[], failed_track1_checks=[],
                          visual_style_detected="diagram", actionable_diagnosis="retain"))
        v.validate_eval_report(report)
        for name, bad in (("joint_score", 1.1), ("joint_pass", 1), ("constraint_violations", ["fail"]),
                          ("rsi_feedback", {}), ("paradigm_tag", "private")):
            with self.subTest(name=name), self.assertRaises(v.ValidationError):
                v.validate_eval_report({**report, name: bad})


if __name__ == "__main__":
    unittest.main()
