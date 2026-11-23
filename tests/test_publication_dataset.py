"""Admission and review selection checks; saved-array verification covers actual data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_publication_dataset import native_support, time_support
from analyze_publication_dataset import review_subset, length_bin


class NativeSourceAdmission(unittest.TestCase):
    def test_exact_clock_and_required_endpoint(self):
        candidate={'frame_slice':[0,40]}
        origin={'source_group_id':'AMASS/CMU/sub/x.npz','start_frame_20fps':0,'end_frame_20fps':41}
        reason,detail=time_support(candidate,origin,{'fps':60.,'frames':124})
        self.assertIsNone(reason)
        self.assertEqual(detail['last_required_20hz_endpoint_source_frame'],120)
        self.assertEqual(time_support(candidate,origin,{'fps':120.000045,'frames':250})[0],'nonexact_60_120Hz')
        self.assertEqual(time_support(candidate,origin,{'fps':60.,'frames':120})[0],'required_endpoint_unavailable')

    def test_terminal_partial_20hz_step_keeps_required_endpoint(self):
        candidate={'frame_slice':[0,40]}
        origin={'source_group_id':'AMASS/CMU/sub/x.npz','start_frame_20fps':0,'end_frame_20fps':41}
        reason,detail=time_support(candidate,origin,{'fps':60.,'frames':121})
        self.assertIsNone(reason)
        self.assertEqual(detail['available_source_slice'],[0,121])
        self.assertEqual(detail['builder_end_frame_20fps'],-1)
        self.assertEqual(time_support(candidate,origin,{'fps':60.,'frames':120})[0],'required_endpoint_unavailable')

    def test_no_subinterval_or_out_of_length_support(self):
        origin={'source_group_id':'AMASS/CMU/sub/x.npz','start_frame_20fps':0,'end_frame_20fps':201}
        native={'fps':60.,'frames':1000}
        for frame_slice in ([1,80],[0,39],[0,197]):
            self.assertEqual(time_support({'frame_slice':frame_slice},origin,native)[0],'not_full_40_to_196_frames')

    def test_native_finite_and_schema_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'source.npz'
            arrays=dict(poses=np.zeros((41,72)),trans=np.zeros((41,3)),betas=np.zeros(10),mocap_framerate=np.array(60.))
            np.savez(path,**arrays)
            self.assertTrue(native_support(path)['finite_source_arrays'])
            arrays['trans'][0,0]=np.nan;np.savez(path,**arrays)
            with self.assertRaisesRegex(ValueError,'Nonfinite'):native_support(path)
            arrays['trans']=np.zeros((42,3));np.savez(path,**arrays)
            with self.assertRaisesRegex(ValueError,'schema mismatch'):native_support(path)


class StratifiedReview(unittest.TestCase):
    def test_deterministic_all_strata_and_train_only(self):
        rows=[dict(motion_id=str(i),split='train' if i<140 else 'val',
            source_group_id='AMASS/'+('A' if i%2 else 'B')+'/x/'+str(i),frames=[40,90,130,180][i%4]) for i in range(160)]
        chosen,strata=review_subset(rows)
        self.assertEqual(len(chosen),128)
        self.assertEqual(review_subset(list(reversed(rows))),(chosen,strata))
        self.assertFalse(chosen & {r['motion_id'] for r in rows if r['split']=='val'})
        train_strata={(r['source_group_id'].split('/')[1],length_bin(r['frames'])) for r in rows if r['split']=='train'}
        selected_strata={(r['source_group_id'].split('/')[1],length_bin(r['frames'])) for r in rows if r['motion_id'] in chosen}
        self.assertEqual(train_strata,selected_strata)

    def test_strata_cannot_be_silently_dropped(self):
        rows=[dict(motion_id=str(i),split='train',source_group_id=f'AMASS/{i}/x.npz',frames=40) for i in range(4)]
        with self.assertRaisesRegex(ValueError,'too small'):review_subset(rows,target=3)


if __name__=='__main__':unittest.main()
