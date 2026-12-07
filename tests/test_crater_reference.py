from dataclasses import replace
import unittest
import numpy as np

from kinect.crater.scenes import Scene, render
from kinect.crater.metrics import area_metrics
from kinect.crater.physical import measured_truth
from kinect.terrain.pipeline import TerrainPipeline


class ReferenceEvidenceTests(unittest.TestCase):
    def process(self, scene):
        frame,config,_,truth = render(scene)
        result = TerrainPipeline(config).process(frame)
        return frame,config,result,truth

    def test_broad_bowl_is_detected_without_surrounding_local_support(self):
        _,config,result,truth = self.process(Scene(kind="bowl",width_m=1.2,span_m=1.2,depth_m=.3))
        metrics = area_metrics(result.grid,truth,config.resolution_m)
        self.assertGreater(metrics["hazard_coverage"],.5)
        self.assertTrue(result.grid["reference_negative_evidence"].any())
        crossing = next(o for o in result.observations if o["type"]=="ABSENT_REFERENCE_SUPPORT")
        self.assertEqual(crossing["observed_height_range_m"],[None,None])
        self.assertEqual(metrics["false_ground_area_m2"],0)
        self.assertGreater(metrics["useful_support_fraction"],.2)

    def test_dropout_blocks_clearance_without_becoming_a_crater(self):
        _,config,result,truth = self.process(Scene(kind="dropout",noise_m=.002,dropout_fraction=.02,seed=27))
        metrics = area_metrics(result.grid,truth,config.resolution_m)
        self.assertFalse(result.grid["reference_negative_evidence"].any())
        self.assertFalse(result.grid["negative_evidence"].any())
        self.assertEqual(metrics["false_ground_area_m2"],0)
        self.assertEqual(metrics["blocked_unsupported_fraction"],1)

    def test_unobservable_edge_is_blocked_but_not_invented(self):
        _,config,result,truth = self.process(Scene(kind="edge"))
        metrics = area_metrics(result.grid,truth,config.resolution_m)
        self.assertEqual(metrics["hazard_coverage"],0)
        self.assertEqual(metrics["blocked_hazard_fraction"],1)
        self.assertGreater(metrics["useful_support_fraction"],.2)

    def test_partial_support_is_not_whole_cell_clearance(self):
        _,_,result,_ = self.process(Scene(kind="recess",width_m=.7,depth_m=.18))
        g = result.grid
        self.assertTrue((g["partial_support"] & ~g["observed_support"]).any())
        self.assertTrue(np.all(g["reference_support_fraction"][g["observed_support"]] >= 1-1e-9))
        np.testing.assert_array_equal(g["observed_support"],g["clearance_candidate"])

    def test_invalid_ground_and_stale_frames_cannot_emit_reference_evidence(self):
        frame,config,_,_ = self.process(Scene())
        for capture,now in ((replace(frame,depth_raw=np.zeros_like(frame.depth_raw)),None),(frame,1)):
            result = TerrainPipeline(config).process(capture,now=now)
            self.assertFalse(result.grid["observed_support"].any())
            self.assertFalse(result.grid["reference_negative_evidence"].any())

    def test_reference_hazards_persist_in_stationary_history(self):
        frame,config,_,_ = render(Scene(kind="bowl",width_m=1.2,span_m=1.2,depth_m=.3))
        pipeline = TerrainPipeline(config,accumulate=True)
        first = pipeline.process(frame)
        missing = replace(frame,sequence_id=1,receive_timestamp=.1,depth_capture_timestamp=.1,
                          depth_raw=np.zeros_like(frame.depth_raw))
        second = pipeline.process(missing)
        np.testing.assert_array_equal(second.metadata["history"]["reference_negative_evidence"],
                                      first.grid["reference_negative_evidence"])


class PhysicalTruthTests(unittest.TestCase):
    def setUp(self):
        self.config = Scene().config()
        self.measurements = dict(schema_version=1,config_id=self.config.config_id,
                                 provenance="unit-test independent fixture measurements",boundary_uncertainty_m=.01,
                                 hazards=[dict(kind="ellipse",bounds_xy_m=[2,2.7,-.35,.35])],
                                 verified_support=[dict(kind="rectangle",bounds_xy_m=[1,1.8,-.8,.8])])

    def test_measurements_do_not_require_detector_predictions(self):
        truth = measured_truth(self.config,self.measurements)
        self.assertTrue(truth["hazard"].any())
        self.assertTrue(truth["visible_support"].any())
        self.assertFalse((truth["visible_support"] & truth["unsupported"]).any())
        self.assertFalse(truth["visible_rim"].any())
        unknown = area_metrics({},truth,self.config.resolution_m)
        self.assertEqual(unknown["blocked_hazard_fraction"],1)
        self.assertEqual(unknown["hazard_coverage"],0)
        self.assertEqual(unknown["useful_support_fraction"],0)

    def test_mismatched_profile_and_missing_measurements_are_rejected(self):
        for edits in (dict(config_id="wrong"),dict(provenance=""),dict(boundary_uncertainty_m=-.01)):
            with self.assertRaises(ValueError):
                measured_truth(self.config,dict(self.measurements,**edits))


if __name__ == "__main__":
    unittest.main()
