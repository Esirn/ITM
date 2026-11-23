"""Semantic checks for clocks, capture boundaries, discovery and integration."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import core

class ReaderTests(unittest.TestCase):
    def test_integer_milliseconds(self):
        t=core.parse_device_clock('2026-11-6 17:31:13.67')
        self.assertEqual(t.microsecond,67000)
        self.assertAlmostEqual((t-core.parse_device_clock('2026-11-6 17:31:12.967')).total_seconds(),.1)

    def test_new_capture_uses_clock_join_not_equal_row_indices(self):
        r=core.load_record('20261106T181211325');c=r['analysis']['CSV']
        self.assertEqual(r['summary']['frames'],261)
        self.assertEqual(c['same_clock_matched_BIN_frames'],260)
        self.assertEqual(c['complete_aligned_BIN_frames'],259)
        self.assertAlmostEqual(c['CSV_start_minus_BIN_start_seconds'],-.1)
        self.assertEqual(c['alignment'][0]['CSV_clock_shift_frames_for_BIN_frame'],0)
        for field in c['alignment'][1:12]:
            self.assertEqual(field['CSV_clock_shift_frames_for_BIN_frame'],1)
            self.assertLessEqual(field['aligned_max_abs_error'],.00050001)
        self.assertTrue(all(v is None for v in r['data']['csv']['a'][-1]))
        json.dumps(r['data'],allow_nan=False)

    def test_constant_acceleration_and_velocity_constraint(self):
        t=np.linspace(0,2,21);a=np.tile([0.,0.,1.],(21,1))
        v,p=core.integrate(a,t)
        np.testing.assert_allclose(v[:,2],t,atol=1e-12)
        np.testing.assert_allclose(p[:,2],.5*t*t,atol=1e-12)
        self.assertLess(np.linalg.norm(core.integrate(a,t,True)[0][-1]),1e-12)

    def test_directory_discovery_and_changed_record_invalidation(self):
        header,body=(core.DATA_ROOT/'20261106T181211325/data_0.bin').read_bytes().split(b'\r\n',1)
        with tempfile.TemporaryDirectory(prefix='itm-wit-discovery-') as temp:
            with patch.object(core,'DATA_ROOT',Path(temp)):
                self.assertEqual(core.list_recordings(),[])
                folder=Path(temp)/'20300101T000000000';folder.mkdir()
                (folder/'data_0.bin').write_bytes(header+b'\r\n'+body[:6*54])
                (folder/'info.txt').write_text('fixture version A')
                rows=core.list_recordings();self.assertTrue(rows[0]['ready'])
                self.assertEqual(rows[0]['frames'],6)
                self.assertEqual(core.load_record(folder.name)['notes'],'fixture version A')
                (folder/'info.txt').write_text('fixture version B extended')
                self.assertEqual(core.load_record(folder.name)['notes'],'fixture version B extended')

    def test_incomplete_packets_rejected(self):
        raw=(core.DATA_ROOT/'20261106T181211325/data_0.bin').read_bytes()
        with tempfile.TemporaryDirectory(prefix='itm-wit-truncated-') as temp:
            p=Path(temp)/'broken.bin';p.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):core.read_binary(p)

    def test_gap_disables_cross_gap_integration(self):
        header,body=(core.DATA_ROOT/'20261106T181211325/data_0.bin').read_bytes().split(b'\r\n',1)
        packet=np.frombuffer(body[:6*54],np.uint8).reshape(-1,54).copy()
        packet[3:,17]+=1 # Deliberate gap in isolated fixture; never modifies source.
        with tempfile.TemporaryDirectory(prefix='itm-wit-gap-') as temp:
            with patch.object(core,'DATA_ROOT',Path(temp)):
                folder=Path(temp)/'20300102T000000000';folder.mkdir()
                (folder/'data_0.bin').write_bytes(header+b'\r\n'+packet.tobytes())
                r=core.load_record(folder.name)
                self.assertEqual(r['summary']['missing_support_gaps'],1)
                self.assertEqual(r['data']['paths'],{})
                self.assertIn('未跨缺口积分',core.render_player(r))

    def test_directory_name_rejects_traversal(self):
        with self.assertRaises(ValueError):core.folder_for('../data_wit')

if __name__=='__main__':unittest.main()
