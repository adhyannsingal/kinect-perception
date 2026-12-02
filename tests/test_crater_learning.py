import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'optional torch dependency is not installed')
class LearningTests(unittest.TestCase):
    def test_training_checkpoint_round_trip_and_heldout_leakage(self):
        from kinect.crater.learning import train,load_model,predict,evaluate
        from kinect.crater.data import LABELS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); records=[]
            for i,split in enumerate(('train','val','test')):
                depth=np.full((16,16),1000+i*100,np.uint16)
                labels=np.zeros((16,16),np.uint8); labels[4:8]=1; labels[8:12]=2
                depth[0]=0; labels[0]=255
                name=f'{split}.npz'
                np.savez(root/name,depth_mm=depth,labels=labels)
                records.append(dict(id=split,path=name,split=split,group_id=split,domain='synthetic'))
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps(dict(schema_version=1,labels=LABELS,records=records)))
            checkpoint=train(manifest,root/'model',epochs=1,batch_size=1)
            model,metadata=load_model(checkpoint)
            depth=np.load(root/'test.npz')['depth_mm']
            p=predict(model,depth)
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
