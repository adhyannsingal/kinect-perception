"""Real process-boundary tests for stalled capture and regression checks for live I/O."""

from dataclasses import replace
from functools import partial
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kinect.terrain.capture import CaptureSample, NativeCamera
from kinect.terrain.config import TerrainConfig
from kinect.terrain.fixtures import fixture, synthetic_config
from kinect.terrain.supervisor import SupervisedFrameSource


class TestCamera:
    """Picklable fake native reader; failure state persists across spawned workers."""
    def __init__(self, *, include_rgb=True, mode="normal", marker=None):
        self.include_rgb, self.mode = include_rgb, mode
        self.sequence = 0
        self.fail = False
        if marker is not None:
            marker = Path(marker)
            self.fail = not marker.exists()
            marker.touch()

    def read(self):
        if self.mode == "error" or self.mode == "error_once" and self.fail:
            raise RuntimeError("USB disconnected (test)")
        if self.mode == "block" or self.mode == "block_once" and self.fail and self.sequence > 0:
            time.sleep(60)
        time.sleep(.005)
        self.sequence += 1
        stamp = 1 if self.mode == "freeze_once" and self.fail else self.sequence
        return CaptureSample(np.full((16,16),1000+self.sequence%200,np.uint16),float(stamp),time.monotonic(),
                             np.full((16,16,3),self.sequence%200,np.uint8) if self.include_rgb else None,
                             float(stamp) if self.include_rgb else None)

    def close(self):
        pass


class CaptureSupervisorTests(unittest.TestCase):
    def config(self):
        return replace(synthetic_config(),stream_width=16,stream_height=16,maximum_input_age_s=.1)

    def test_shared_frame_is_owned_latest_and_skip_count_is_not_usb_loss(self):
        with SupervisedFrameSource(self.config(),"test",camera_factory=TestCamera,include_rgb=False,
                                   startup_timeout_s=5) as source:
            first = source.get(timeout=5)
            original = first.depth_raw.copy()
            time.sleep(.08)
            second = source.get(timeout=1)
            self.assertGreater(second.sequence_id,first.sequence_id+1)
            self.assertEqual(source.dropped_frames,second.sequence_id-1)
            np.testing.assert_array_equal(first.depth_raw,original)
            self.assertIsNone(second.rgb)
            diagnostics = source.diagnostics()
            self.assertIsNone(diagnostics['native_usb_packet_loss_count'])
            self.assertEqual(diagnostics['consumer_skipped_frames'],source.dropped_frames)
            self.assertEqual(diagnostics['capture_restart_count'],0)
        self.assertIsNone(source.process)
        with self.assertRaisesRegex(RuntimeError,'closed'):
            source.get()

    def test_transient_native_error_reopens_in_a_new_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory = partial(TestCamera,mode='error_once',marker=str(Path(tmp)/'attempt'))
            with SupervisedFrameSource(self.config(),'test',camera_factory=factory,
                    startup_timeout_s=5,restart_backoff_s=.01) as source:
                frame = source.get(timeout=8)
                self.assertGreaterEqual(frame.sequence_id,0)
                self.assertEqual(source.restart_count,1)
                self.assertIn('USB disconnected',source.last_error)
                self.assertEqual(source.diagnostics()['capture_state'],'STREAMING')

    def test_blocked_native_read_is_terminated_and_sequences_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory = partial(TestCamera,mode='block_once',marker=str(Path(tmp)/'attempt'))
            with SupervisedFrameSource(self.config(),'test',camera_factory=factory,
                    startup_timeout_s=5,stall_timeout_s=.15,restart_backoff_s=.01) as source:
                first = source.get(timeout=5)
                pid = source.process.pid
                time.sleep(.2)
                second = source.get(timeout=8)
                self.assertNotEqual(source.process.pid,pid)
                self.assertGreater(second.sequence_id,first.sequence_id)
                self.assertEqual(source.restart_count,1)
                self.assertIn('stall deadline',source.last_error)

    def test_frozen_device_timestamp_is_not_refreshed_by_host_receives(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory = partial(TestCamera,mode='freeze_once',marker=str(Path(tmp)/'attempt'))
            with SupervisedFrameSource(self.config(),'test',camera_factory=factory,
                    startup_timeout_s=5,stall_timeout_s=.15,restart_backoff_s=.01) as source:
                source.get(timeout=5)
                time.sleep(.12)
                with self.assertRaises(TimeoutError):
                    source.get(timeout=.005)
                self.assertEqual(source.diagnostics()['capture_state'],'STALE')
                time.sleep(.05)
                frame = source.get(timeout=8)
                self.assertEqual(source.restart_count,1)
                self.assertLess(time.monotonic()-frame.depth_capture_timestamp,.1)

    def test_retry_limit_is_explicit_and_leaves_no_worker(self):
        factory=partial(TestCamera,mode='error')
        with SupervisedFrameSource(self.config(),'test',camera_factory=factory,
                startup_timeout_s=5,max_restarts=1,restart_backoff_s=.01) as source:
            with self.assertRaisesRegex(RuntimeError,'restart limit exhausted.*USB disconnected'):
                source.get(timeout=8)
            self.assertIsNone(source.process)
            self.assertEqual(source.diagnostics()['capture_state'],'ERROR')

    def test_startup_deadline_bounds_a_reader_that_never_returns(self):
        with SupervisedFrameSource(self.config(),'test',camera_factory=partial(TestCamera,mode='block'),
                startup_timeout_s=1,max_restarts=0) as source:
            with self.assertRaisesRegex(RuntimeError,'startup deadline'):
                source.get(timeout=5)
            self.assertIsNone(source.process)

    def test_invalid_deadlines_and_real_synthetic_capture_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'synthetic'):
            SupervisedFrameSource(synthetic_config(),'bad')
        for kwargs in ({'startup_timeout_s':0},{'stall_timeout_s':float('nan')},{'max_restarts':-1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SupervisedFrameSource(self.config(),'bad',camera_factory=TestCamera,**kwargs)


class NativeCameraTests(unittest.TestCase):
    def driver(self):
        driver=Mock(DEPTH_MM=2,VIDEO_RGB=1)
        driver.num_devices.return_value=1
        driver.sync_get_depth.return_value=(np.full((16,16),1500,np.uint16),1000)
        driver.sync_get_video.return_value=(np.zeros((16,16,3),np.uint8),1001)
        return driver

    def test_depth_only_never_starts_rgb_and_does_not_fabricate_rgb(self):
        driver=self.driver()
        with patch('kinect.terrain.capture.importlib.import_module',return_value=driver):
            camera=NativeCamera(include_rgb=False)
            sample=camera.read()
            self.assertIsNone(sample.rgb)
            self.assertIsNone(sample.rgb_timestamp_s)
            driver.sync_get_video.assert_not_called()
            camera.close()
            driver.sync_stop.assert_called_once()

    def test_depth_is_owned_before_rgb_read_and_receipt_time_is_not_rgb_time(self):
        driver=self.driver()
        original=driver.sync_get_depth.return_value[0]
        def rgb():
            original[:]=0
            return np.zeros((16,16,3),np.uint8),1001
        driver.sync_get_video.side_effect=lambda **kw: rgb()
        with patch('kinect.terrain.capture.time.monotonic',return_value=42.), \
             patch('kinect.terrain.capture.importlib.import_module',return_value=driver):
            camera=NativeCamera()
            sample=camera.read()
            self.assertTrue((sample.depth_mm==1500).all())
            self.assertEqual(sample.depth_receive_timestamp,42.)
            self.assertEqual(driver.method_calls[-2][0],'sync_get_depth')
            self.assertEqual(driver.method_calls[-1][0],'sync_get_video')
            camera.close()


class OutputTests(unittest.TestCase):
    def cli(self):
        script=Path(__file__).resolve().parents[1]/'scripts/terrain_perception.py'
        spec=importlib.util.spec_from_file_location('terrain_output_test',script)
        cli=importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        return cli

    def result(self):
        from kinect.terrain.pipeline import TerrainPipeline
        frame=fixture('mixed')[0]
        return frame,TerrainPipeline(synthetic_config()).process(frame)

    def test_grid_export_preserves_evidence_and_omits_only_point_diagnostics(self):
        frame,result=self.result()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            result.export(root/'full.json')
            result.export(root/'grid.json',detail='grid')
            full=json.loads((root/'full.json').read_text()); compact=json.loads((root/'grid.json').read_text())
            self.assertEqual(full['grid'],compact['grid'])
            self.assertEqual(full['observations'],compact['observations'])
            self.assertEqual(full['ground']['plane'],compact['ground']['plane'])
            self.assertNotIn('points_test_ground',compact)
            self.assertNotIn('point_evidence',compact['metadata'])
            self.assertTrue(result.metadata['point_evidence'].size)
            self.assertFalse(list(root.glob('*.partial')))

    def test_latest_only_output_has_bounded_file_count_and_reports_age(self):
        cli=self.cli(); frame,result=self.result()
        with tempfile.TemporaryDirectory() as tmp:
            output=cli.RunOutput(Path(tmp)/'run',synthetic_config(),'live',export_detail='grid',export_every=0)
            with patch.object(cli.time,'monotonic',return_value=.1):
                output.write(frame,result)
                output.write(frame,result)
                output.finish()
            names={p.name for p in output.directory.iterdir()}
            self.assertIn('latest.json',names)
            self.assertNotIn('00000000.json',names)
            health=json.loads((output.directory/'health.json').read_text())
            self.assertTrue(health['fresh_evidence'])
            self.assertAlmostEqual(health['publication_age_s'],.1)
            self.assertEqual(health['source_sequence_id'],frame.sequence_id)
            self.assertEqual(json.loads((output.directory/'performance.json').read_text())['processed_frames'],2)

    def test_export_overrun_is_stale_in_current_health_not_reported_fresh(self):
        cli=self.cli(); frame,result=self.result(); now=[0.]
        original=result.export
        def delayed(*args,**kwargs):
            original(*args,**kwargs)
            now[0]=1.
        with tempfile.TemporaryDirectory() as tmp:
            output=cli.RunOutput(Path(tmp)/'run',synthetic_config(),'live',export_detail='grid',export_every=0)
            with patch.object(cli.time,'monotonic',side_effect=lambda:now[0]),patch.object(result,'export',side_effect=delayed):
                output.write(frame,result)
            health=json.loads((output.directory/'health.json').read_text())
            self.assertEqual(health['state'],'STALE')
            self.assertFalse(health['fresh_evidence'])
            self.assertIn('freshness budget',health['fault_reason'])

    def test_startup_grace_does_not_exhaust_ordinary_timeout_counter(self):
        cli=self.cli(); frame=fixture('flat')[0]; config=synthetic_config()
        source=Mock(dropped_frames=0)
        source.__enter__=Mock(return_value=source);source.__exit__=Mock(return_value=False)
        source.get.side_effect=[TimeoutError('warming up'),frame]
        source.diagnostics.return_value={'capture_state':'INITIALIZING'}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config.save(root/'config.json')
            with patch.object(cli,'LatestFrameSource',return_value=source),patch.object(cli.time,'monotonic',return_value=0):
                cli.main(['live','--config',str(root/'config.json'),'--output',str(root/'run'),
                          '--frames','1','--max-timeouts','1'])
            self.assertEqual(source.get.call_count,2)
            self.assertEqual(json.loads((root/'run/performance.json').read_text())['processed_frames'],1)


class GridCoverageTests(unittest.TestCase):
    def test_unique_surface_and_support_occupancy_are_counted_separately(self):
        from kinect.terrain.contracts import GroundModel
        from kinect.terrain.grid import build_grid
        points=np.array([[.01,.01,0.],[.07,.01,0.],[.01,.07,0.],[.07,.07,.3],[.01,.01,0.]])
        model=GroundModel('VALID','test',np.array([0.,0.,1.,0.]),uncertainty_proxy_m=.001)
        for subdivisions in (1,2,4,8):
            config=replace(synthetic_config(),bounds_xy_m=[0,1,0,1],seed_region_xy_m=[0,1,0,1],
                           support_subdivisions=subdivisions)
            grid=build_grid(points,points[:,2],model,config,0.,np.full((10,10),'OUT_OF_VIEW',dtype='<U32'))
            unique_surface=1 if subdivisions==1 else 4
            unique_support=1 if subdivisions==1 else 3
            self.assertEqual(grid['surface_return_coverage'][0,0],unique_surface/subdivisions**2)
            self.assertEqual(grid['spatial_support_coverage'][0,0],unique_support/subdivisions**2)
            self.assertEqual(grid['point_count'][0,0],5)
            self.assertTrue(grid['raised_evidence'][0,0])
            self.assertEqual(grid['surface_return_coverage'][9,9],0)


if __name__=='__main__':
    unittest.main()
