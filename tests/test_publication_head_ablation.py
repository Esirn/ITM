"""Meaningful gates for one-factor paired training and fixed validation plans."""
import unittest
import numpy as np
import torch

from itm.models.mdm_correction import encode_control
from itm.models.mdm_imu_control import MDMIMUControlConfig, install_imu_control
from run_publication_head_ablation import head_schedule, fixed_validation, same_zero_bias_training


class PairedPlans(unittest.TestCase):
    def records(self):
        return [dict(motion_id=str(i),split='train' if i<8 else 'val',source_group_id='source'+str(i),training_admissible=i<8) for i in range(10)]
    def test_head_only_equal_epoch_exposures_and_shared_rng(self):
        rows=head_schedule(self.records(),3,20261012)
        self.assertEqual(rows,head_schedule(list(reversed(self.records())),3,20261012))
        self.assertEqual(len(rows),24)
        for epoch in range(1,4):self.assertEqual({r['motion_id'] for r in rows if r['epoch']==epoch},{str(i) for i in range(8)})
        self.assertEqual({r['sensor_config'] for r in rows},{'head'})
        self.assertNotEqual(rows,head_schedule(self.records(),3,20261013))
    def test_training_admission_and_source_overlap(self):
        rows=self.records();rows[0]['training_admissible']=False
        with self.assertRaisesRegex(ValueError,'admission'):head_schedule(rows,1,7)
        rows=self.records();rows[-1]['source_group_id']=rows[0]['source_group_id']
        with self.assertRaisesRegex(ValueError,'overlap'):head_schedule(rows,1,7)
    def test_fixed_validation_uses_val_and_only_declared_train(self):
        rows=fixed_validation(self.records(),{'1','5'})
        self.assertEqual(len(rows),16)
        self.assertEqual({r['motion_id'] for r in rows},{'1','5','8','9'})
        self.assertEqual(rows,fixed_validation(list(reversed(self.records())),{'5','1'}))
        self.assertEqual({r['timestep'] for r in rows},{100,400,700,900})
        self.assertTrue(all(r['imu_present'] and r['text_present'] for r in rows))


class EqualBiasAndStaticConditions(unittest.TestCase):
    def model(self,mode):
        torch.manual_seed(18)
        model=torch.nn.Module()
        model.seqTransEncoder=torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(8,2,16,dropout=0),2)
        config=MDMIMUControlConfig(latent_dim=8,encoder_heads=2,encoder_layers=1,dropout=.1,
            encoder_variant='ordered_concat',null_mode='strict',time_encoding='physical_sinusoidal',reference_mode=mode)
        install_imu_control(model,config)
        return model
    def conditions(self):
        torch.manual_seed(12);imu=torch.randn(1,5,6,12)
        return dict(imu=imu,imu_reference=imu.clone(),sensor_mask=torch.tensor([[False,False,False,False,True,False]]),
            imu_frame_mask=torch.ones(1,5,dtype=torch.bool),imu_timestamps=torch.arange(5)[None]/20,
            imu_condition_present=torch.tensor([True]))
    def test_both_biases_are_zero_frozen_and_optimizer_excluded(self):
        for mode in ('none','static_delta'):
            model=self.model(mode);parameters=same_zero_bias_training(model)
            optimizer=torch.optim.AdamW(parameters,lr=.01,weight_decay=.01)
            for adapter in model.seqTransEncoder.adapters:
                self.assertFalse(adapter.bias.requires_grad)
                self.assertFalse(any(adapter.bias is p for p in parameters))
            loss=sum(p.square().sum() for p in parameters);loss.backward();optimizer.step()
            for adapter in model.seqTransEncoder.adapters:self.assertEqual(torch.count_nonzero(adapter.bias).item(),0)
    def test_static_valid_absolute_nonzero_and_delta_exact_zero(self):
        for mode in ('none','static_delta'):
            model=self.model(mode);same_zero_bias_training(model);y=self.conditions()
            control,present=encode_control(model.imu_control_encoder,y,mode=mode,seed=914)
            self.assertTrue(present.item())
            self.assertEqual(torch.count_nonzero(control).item()==0,mode=='static_delta')
            y['imu_condition_present']=torch.tensor([False])
            control,present=encode_control(model.imu_control_encoder,y,mode=mode,seed=914)
            self.assertFalse(present.item());self.assertEqual(torch.count_nonzero(control).item(),0)
    def test_paired_initialization_is_identical(self):
        a,b=self.model('none'),self.model('static_delta')
        pa,pb=same_zero_bias_training(a),same_zero_bias_training(b)
        self.assertEqual(sum(p.numel() for p in pa),sum(p.numel() for p in pb))
        for (key,x),(other,y) in zip(a.state_dict().items(),b.state_dict().items()):
            self.assertEqual(key,other);torch.testing.assert_close(x,y,rtol=0,atol=0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
