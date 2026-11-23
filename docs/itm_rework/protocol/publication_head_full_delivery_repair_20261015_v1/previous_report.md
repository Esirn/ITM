# 完整157val单头编码对照

使用8000更新最终权重，三训练种子、三采样重复；MDM仅三个采样重复。未新增训练。

| 方法 | observed_relative_position_mean_m | head_or_wrists_position_joint_proxy_m | observed_relative_velocity_RMSE_m_s | root_path_RMSE_m | matching_score | R_precision_top1_32candidate | FID_fullbody | Diversity_150pairs | observed_relative_jerk_mean_m_s3 | GT_contact_horizontal_speed_proxy_m_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MDM | 0.193625 | 0.748889 | 0.439557 | 0.784756 | 3.349279 | 0.405520 | 0.856033 | 9.392173 | 40.811511 | 0.454514 |
| absolute | 0.134934 | 0.623147 | 0.296272 | 0.672889 | 3.526742 | 0.428875 | 2.017908 | 8.566882 | 57.690244 | 0.267534 |
| delta | 0.150250 | 0.597054 | 0.329913 | 0.633603 | 3.245670 | 0.448691 | 0.964901 | 8.888753 | 53.065755 | 0.321796 |

每模型先平均157来源，再平均3采样重复，最后报告3训练种子均值与标准差；详见summary.json。所有指标有效分母与缺失值保存在pass/逐来源文件。

R-precision采用固定32候选，末组29真实查询补3候选而不纳入补充查询。FID使用全部157全身动作，协方差秩至多156。

All157 development validation sources; no test or held-out-subject claim.
One final8000-update checkpoint per training seed, no best-of sampling or preview selection.
World head / relative head / whole-body paired errors reported separately; accelerometer cannot identify initial velocity.
Head joint / GT contact / floor are proxies, not sensor-mount closure. Jumping is not labelled an airborne failure.
ConditionalMultimodality32x10 is a separate queue and remains uncomputed; no clipped-body FID.
Full-val FID has157 sources and covariance rank at most156; no direct standard-benchmark comparison.
MDM has3 sampling repeats and no independent training seeds; never counted as9 independent runs.

完整对照已完成。请决定：保留参照差分作为后续候选，还是主方法只采用绝对编码、差分仅留作历史消融？
