from dataclasses import replace
import unittest
import numpy as np
from kinect.crater.scenes import Scene, render
from kinect.crater.runtime import learned_proposals
from kinect.terrain.pipeline import TerrainPipeline
from kinect.terrain.contracts import FrameBundle


class CraterRuntimeTests(unittest.TestCase):
    def test_ml_cannot_rewrite_evidence(self):
        frame,config,_,_ = render(Scene())
        result = TerrainPipeline(config).process(frame)
        before = {k:v.copy() for k,v in result.grid.items()}
        proposals = learned_proposals(result,np.ones(frame.depth_raw.shape),config)
        self.assertEqual(proposals['status'],'ADVISORY')
        self.assertTrue(proposals['cells'])
        for k,v in before.items():
            np.testing.assert_array_equal(v,result.grid[k])

    def test_invalid_ground_disables_ml(self):
        frame,config,_,_ = render(Scene())
        result = TerrainPipeline(replace(config,calibration_id=None)).process(frame)
        p = learned_proposals(result,np.ones(frame.depth_raw.shape),config)
        self.assertEqual(p['status'],'UNAVAILABLE')
        self.assertEqual(p['cells'],[])

    def test_negative_history_survives_total_dropout(self):
        frame,config,_,_ = render(Scene(width_m=.4,span_m=.4))
        pipeline = TerrainPipeline(config,accumulate=True)
        a = pipeline.process(frame)
        hazards = a.grid['negative_evidence']|a.grid['edge_evidence']
        self.assertTrue(hazards.any())
        bframe = FrameBundle(frame.session_id,1,np.zeros_like(frame.depth_raw),.1,.1,
                             frame.timestamp_clock_domain,config.calibration_id,config.mount_transform_id)
        b = pipeline.process(bframe)
        history = b.metadata['history']
        self.assertTrue(np.all((history['negative_evidence']|history['edge_evidence'])[hazards]))
        self.assertFalse(history['observed_support'].any())


if __name__=='__main__':
    unittest.main()
