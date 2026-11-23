"""Algebraic checks for existing and conditional-text CFG; not a novelty claim."""
from itm.models.mdm_imu_control import compose_factorized_text_imu_guidance

def current(u,t,i,ti,w=2.5):
    return compose_factorized_text_imu_guidance(u,t,i,ti,text_scale=w,imu_scale=1.,joint_scale=1.)

def conditional_text(u,t,i,ti,w=2.5):
    return compose_factorized_text_imu_guidance(u,t,i,ti,text_scale=w,imu_scale=1.,joint_scale=w)
