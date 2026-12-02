import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from kinect.crater.scenes import Scene, render
from kinect.crater.data import generate_dataset, load_manifest, validate_sample
from kinect.crater.metrics import area_metrics


class SceneTests(unittest.TestCase):
    def points(self,frame,config):
        fx,fy,cx,cy = config.intrinsics_fx_fy_cx_cy
        v,u = np.indices(frame.depth_raw.shape)
        z = frame.depth_raw/1000
        p = np.stack(((u-cx)/fx*z,(v-cy)/fy*z,z),axis=-1)
        T = np.array(config.T_test_ground_from_depth_optical)
        return p@T[:3,:3].T+T[:3,3]

    def test_recess_intersects_real_surfaces_and_occludes_bottom(self):
        scene = Scene()
        frame,config,labels,truth = render(scene)
        p = self.points(frame,config)
        negative = p[labels==1]
        self.assertGreater(len(negative),20)
        self.assertGreaterEqual(negative[:,2].min(),-scene.depth_m-.002)
        x0,x1,y0,y1 = scene.bounds
        faces = np.min(np.stack((abs(negative[:,0]-x0),abs(negative[:,0]-x1),
                                 abs(negative[:,1]-y0),abs(negative[:,1]-y1),
                                 abs(negative[:,2]+scene.depth_m))),axis=0)
        self.assertLess(float(faces.max()),.003)
        self.assertLess(float(abs(p[labels==0,2]).max()),.003)
        self.assertTrue(truth['hazard'].any())

    def test_bowl_surface_equation(self):
        scene = Scene(kind='bowl')
        frame,config,labels,_ = render(scene)
        p = self.points(frame,config)[labels==1]
        self.assertGreater(len(p),10)
        expected = scene.depth_m*(((p[:,0]-scene.near_m-scene.width_m/2)/(scene.width_m/2))**2+
                                 ((p[:,1]-scene.lateral_m)/(scene.span_m/2))**2-1)
        self.assertLess(float(abs(p[:,2]-expected).max()),.004)

    def test_missing_depth_control_is_not_a_crater_label(self):
        f,c,labels,truth = render(Scene(kind='dropout',dropout_fraction=.1))
        self.assertFalse(truth['hazard'].any())
        self.assertTrue(truth['unsupported'].any())
        self.assertTrue(np.all(labels[f.depth_raw==0]==255))
        self.assertFalse(np.any(labels==1))

    def test_hidden_floor_is_not_invented(self):
        f,c,labels,truth = render(Scene(kind='edge'))
        self.assertTrue(truth['hazard'].any())
        self.assertTrue(np.any(f.depth_raw==0))
        p = self.points(f,c)
        self.assertTrue(np.all(p[labels==1,2]>=-.182))
        # Analytic closest intersections: a front-facing observer cannot see a
        # far floor when the scene does not contain one.
        self.assertTrue(np.all(labels[f.depth_raw==0]==255))

    def test_seed_pose_and_parameters(self):
        scene = Scene(noise_m=.005,dropout_fraction=.1,seed=9)
        a,c,labels,t = render(scene)
        b,_,_,_ = render(scene)
        np.testing.assert_array_equal(a.depth_raw,b.depth_raw)
        self.assertNotEqual(c.config_id,Scene(pitch_deg=30).config().config_id)
        for kwargs in ({'width_m':0},{'pitch_deg':float('nan')},{'dropout_fraction':2}):
            with self.assertRaises(ValueError):
                Scene(**kwargs)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.truth = dict(hazard=np.ones((10,10),bool),unsupported=np.ones((10,10),bool),
                          visible_support=np.zeros((10,10),bool),rim=np.ones((10,10),bool))

    def test_tiny_overlap_and_unknown(self):
        p = np.zeros((10,10),bool); p[0,0]=True
        m = area_metrics({'negative_evidence':p},self.truth,.1)
        self.assertAlmostEqual(m['hazard_coverage'],.01)
        self.assertAlmostEqual(m['unknown_hazard_fraction'],.99)
        empty = area_metrics({},self.truth,.1)
        self.assertEqual(empty['hazard_coverage'],0)
        self.assertEqual(empty['unknown_hazard_fraction'],1)

    def test_conflicts_do_not_count_as_clear(self):
        support = np.ones((10,10),bool)
        m = area_metrics(dict(observed_support=support,negative_evidence=support),self.truth,.1)
        self.assertEqual(m['false_ground_area_m2'],0)
        self.assertEqual(m['mixed_hazard_fraction'],1)
        m = area_metrics(dict(observed_support=support),self.truth,.1)
        self.assertAlmostEqual(m['false_ground_area_m2'],1)
        self.assertEqual(m['false_ground_fraction'],1)

    def test_all_unknown_loses_useful_support(self):
        self.truth['visible_support'][:]=True
        self.assertEqual(area_metrics({},self.truth,.1)['useful_support_fraction'],0)


class DataTests(unittest.TestCase):
    def test_manifest_leakage_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'
            manifest = generate_dataset(root,2,seed=4)
            path = root/'manifest.json'
            load_manifest(path)
            leaked = copy.deepcopy(manifest)
            leaked['records'][2]['group_id']=leaked['records'][0]['group_id']
            path.write_text(json.dumps(leaked))
            with self.assertRaisesRegex(ValueError,'group leaks'):
                load_manifest(path)
            leaked = copy.deepcopy(manifest)
            leaked['records'][2]['path']=leaked['records'][0]['path']
            path.write_text(json.dumps(leaked))
            with self.assertRaisesRegex(ValueError,'identical depth'):
                load_manifest(path)

    def test_physical_annotation_preserves_missing_depth_and_provenance(self):
        from kinect.crater.data import LABELS, annotate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth = np.full((16,16),1000,np.uint16); depth[0]=0
            labels = np.full((16,16),255,np.uint8)
            np.savez(root/'frame.npz',depth_mm=depth,labels=labels)
            manifest = dict(schema_version=1,labels=LABELS,records=[dict(
                id='scene:0',path='frame.npz',split='train',group_id='scene',domain='physical',annotation_source=None)])
            path = root/'manifest.json'; path.write_text(json.dumps(manifest))
            polygons = root/'polygons.json'
            polygons.write_text(json.dumps([dict(label=1,points_uv=[[0,0],[10,0],[10,10],[0,10]])]))
            annotate(path,'scene:0',polygons,'test manual measurement reference')
            checked = load_manifest(path)
            self.assertEqual(checked['records'][0]['annotation_source'],'test manual measurement reference')
            with np.load(root/'frame.npz') as z:
                np.testing.assert_array_equal(z['depth_mm'],depth)
                self.assertTrue(np.all(z['labels'][0]==255))
                self.assertEqual(z['labels'][5,5],1)
                self.assertEqual(z['labels'][15,15],255)

    def test_invalid_and_unlabelled_samples(self):
        depth=np.ones((8,8),np.uint16); labels=np.full((8,8),255,np.uint8)
        with self.assertRaisesRegex(ValueError,'no manual'):
            validate_sample(depth,labels)
        validate_sample(depth,labels,require_labels=False)
        labels[0,0]=1; depth[0,0]=0
        with self.assertRaisesRegex(ValueError,'missing depth'):
            validate_sample(depth,labels)


if __name__=='__main__':
    unittest.main()
