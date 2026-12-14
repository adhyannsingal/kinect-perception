import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
import numpy as np
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'optional torch dependency is not installed')
class LearningTests(unittest.TestCase):
    def test_reference_features_and_missing_profile_contract(self):
        from kinect.crater.learning import inputs,DepthNet,predict
        from kinect.crater.scenes import Scene,render
        frame,config,labels,_ = render(Scene(kind='flat'))
        features = inputs(frame.depth_raw,config)
        self.assertEqual(features.shape,(3,*frame.depth_raw.shape))
        self.assertLess(float(abs(features[2][labels==0]).max()),.01)
        self.assertTrue(np.all(features[:,frame.depth_raw==0]==0))
        with self.assertRaisesRegex(ValueError,'profile'):
            predict(DepthNet(),frame.depth_raw)

    def test_legacy_checkpoint_still_accepts_two_channel_depth(self):
        from kinect.crater.learning import LegacyDepthNet,load_model,predict,PREPROCESS
        from kinect.crater.data import LABELS
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'legacy.pt'
            torch.save(dict(schema_version=1,architecture='DepthNet-v1',preprocessing=PREPROCESS,
                            labels=LABELS,state_dict=LegacyDepthNet().state_dict()),path)
            model,_=load_model(path)
            self.assertEqual(predict(model,np.ones((16,16),np.uint16)*1000).shape,(16,16))

    def test_ignored_pixels_cannot_change_training_loss(self):
        from kinect.crater.learning import segmentation_loss
        logits=torch.randn(1,3,8,8)
        labels=torch.zeros((1,8,8),dtype=torch.long); labels[:,0]=255; labels[:,2:4]=1
        before=segmentation_loss(logits,labels,torch.ones(3))
        logits[:,:,0]=1000
        after=segmentation_loss(logits,labels,torch.ones(3))
        self.assertAlmostEqual(float(before),float(after),places=6)

    def test_training_checkpoint_round_trip_and_heldout_leakage(self):
        from kinect.crater.learning import train,load_model,predict,evaluate
        from kinect.crater.data import LABELS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); records=[]
            for i,split in enumerate(('train','val','test')):
                from kinect.terrain.fixtures import synthetic_config
                config = replace(synthetic_config(),stream_width=16,stream_height=16,
                                 intrinsics_fx_fy_cx_cy=[20,20,7.5,7.5])
                depth=np.full((16,16),1000+i*100,np.uint16)
                labels=np.zeros((16,16),np.uint8); labels[4:8]=1; labels[8:12]=2
                depth[0]=0; labels[0]=255
                name=f'{split}.npz'
                np.savez(root/name,depth_mm=depth,labels=labels)
                records.append(dict(id=split,path=name,split=split,group_id=split,domain='synthetic',config=config.__dict__))
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=1,labels=LABELS,records=records)))
            checkpoint=train(manifest,root/'model',epochs=1,batch_size=1)
            model,metadata=load_model(checkpoint)
            depth=np.load(root/'test.npz')['depth_mm']
            p=predict(model,depth,config)
            self.assertEqual(p.shape,depth.shape)
            self.assertTrue(np.all(p[depth==0]==0))
            self.assertFalse(metadata['physical_qualification'])
            report=evaluate(manifest,checkpoint,root/'report.json')
            self.assertEqual(report['groups'],1)
            records[2]['group_id']='train'
            # New manifest has no train row, so only checkpoint provenance catches leakage.
            manifest.write_text(json.dumps(dict(schema_version=1,labels=LABELS,records=[records[2]])))
            with self.assertRaisesRegex(ValueError,'overlap checkpoint'):
                evaluate(manifest,checkpoint,root/'leaked.json')


if __name__=='__main__':
    unittest.main()
