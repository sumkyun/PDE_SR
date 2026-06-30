# strict f(t,x) formula-match smoke report

Primary final metric: `f_expression_match`.
Iteration/search objective: `nmse`.
NMSE is reported only as secondary final evidence.

| case | arm | support F1 | missing terms | extra terms | secondary train f-NMSE | candidate formula |
| --- | --- | ---: | --- | --- | ---: | --- |
| HFXT_POLY_001 | oracle_derivatives | 1.000 | - | - | 3.54e-20 | `4.8*(x*(1-x)*(1+0.45*(x-0.5))) +1.68*(t*x*(1-x)*(1+0.45*(x-0.5))) +0.864*(t^2*x*(1-x)*(1+0.45*(x-0.5)))` |
| HFXT_POLY_001 | raw_finite_difference | 0.750 | - | extra_t, mixed_envelope_t | 9.04e-06 | `4.80645*(x*(1-x)*(1+0.45*(x-0.5))) +1.75969*(t*x*(1-x)*(1+0.45*(x-0.5))) +0.860453*(t^2*x*(1-x)*(1+0.45*(x-0.5))) +0.0129421*(t) -0.140807*(t*x*(1-x)*(1+0.25*cos(2*pi*x)))` |
| HFXT_POLY_001 | smoothed_finite_difference | 0.500 | poly_t2 | extra_t, mixed_envelope_sin_2p5pit, mixed_envelope_t | 0.0139 | `3.85763*(x*(1-x)*(1+0.45*(x-0.5))) +1.69679*(t*x*(1-x)*(1+0.45*(x-0.5))) -0.763469*(t) +7.38558*(t*x*(1-x)*(1+0.25*cos(2*pi*x))) +0.530704*(sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x)))` |
| HFXT_POLY_001 | nn_pinn_ad_surrogate | 0.500 | poly_base | extra_const, extra_sin_2pi_x, extra_x | 0.187 | `0.961042*(1) -0.0715173*(x) +0.999846*(t*x*(1-x)*(1+0.45*(x-0.5))) -0.923391*(t^2*x*(1-x)*(1+0.45*(x-0.5))) +0.0040495*(sin(2*pi*x))` |
| HFXT_POLY_001 | joint_forward_baseline | 0.000 | poly_base, poly_t, poly_t2 | - | 1 | `0` |
| HFXT_FOURIER_001 | oracle_derivatives | 1.000 | - | - | 2.22e-22 | `1.87*(sin(pi*x)) +1.7*(sin(pi*x)*sin(2*pi*t)) +0.65*(sin(3*pi*x)*cos(1.5*pi*t))` |
| HFXT_FOURIER_001 | raw_finite_difference | 0.750 | - | extra_cos_2pi_t, mixed_envelope_t | 0.00136 | `1.95949*(sin(pi*x)) +1.64766*(sin(pi*x)*sin(2*pi*t)) +0.60119*(sin(3*pi*x)*cos(1.5*pi*t)) +0.0496993*(cos(2*pi*t)) -1.22256*(t*x*(1-x)*(1+0.25*cos(2*pi*x)))` |
| HFXT_FOURIER_001 | smoothed_finite_difference | 0.750 | - | extra_const, mixed_envelope_const | 0.0107 | `1.4791*(sin(pi*x)) +1.73543*(sin(pi*x)*sin(2*pi*t)) +0.602823*(sin(3*pi*x)*cos(1.5*pi*t)) -0.524879*(1) +4.22831*(x*(1-x)*(1+0.25*cos(2*pi*x)))` |
| HFXT_FOURIER_001 | nn_pinn_ad_surrogate | 0.250 | fourier_sin_3pi_cos_1p5pit, fourier_sin_pi_sin_2pit | extra_const, extra_cos_2pi_t, extra_t, extra_x | 0.402 | `1.10377*(1) -0.0843873*(x) +0.0590538*(sin(pi*x)) -0.0251947*(cos(2*pi*t)) -0.0630971*(t)` |
| HFXT_FOURIER_001 | joint_forward_baseline | 0.000 | fourier_sin_3pi_cos_1p5pit, fourier_sin_pi_const, fourier_sin_pi_sin_2pit | - | 1 | `0` |
| HFXT_LOCALIZED_001 | oracle_derivatives | 1.000 | - | - | 3.82e-15 | `6*(x*(1-x)*exp(-((t-0.52)^2/0.055+(x-0.32)^2/0.030))) -4.19998*(x*(1-x)*exp(-((t-1.18)^2/0.075+(x-0.70)^2/0.045)))` |
| HFXT_LOCALIZED_001 | raw_finite_difference | 0.286 | localized_ood_bump | fourier_sin_pi_sin_2pit, mixed_cross_sin, mixed_envelope_sin_2p5pit, poly_base | 0.0016 | `5.83851*(x*(1-x)*exp(-((t-0.52)^2/0.055+(x-0.32)^2/0.030))) +0.0634446*(sin(pi*x)*sin(2*pi*t)) -0.025022*(x*(1-x)*(1+0.45*(x-0.5))) -0.136795*(sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x))) +0.0137648*(sin(2*pi*x)*sin(pi*t))` |
| HFXT_LOCALIZED_001 | smoothed_finite_difference | 0.286 | localized_ood_bump | extra_sin_2pi_x, extra_t, fourier_sin_pi_sin_2pit, mixed_envelope_sin_2p5pit | 0.00228 | `5.75603*(x*(1-x)*exp(-((t-0.52)^2/0.055+(x-0.32)^2/0.030))) +0.0673839*(sin(pi*x)*sin(2*pi*t)) +0.011168*(sin(2*pi*x)) -0.162612*(sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x))) -0.013628*(t)` |
| HFXT_LOCALIZED_001 | nn_pinn_ad_surrogate | 0.000 | localized_ood_bump, localized_train_bump | extra_const, extra_cos_2pi_t, extra_sin_2pi_x, extra_x, fourier_sin_pi_const | 0.932 | `0.0320489*(1) -0.0363535*(x) +0.0067093*(sin(pi*x)) +0.00315552*(sin(2*pi*x)) +0.00156723*(cos(2*pi*t))` |
| HFXT_LOCALIZED_001 | joint_forward_baseline | 0.000 | localized_ood_bump, localized_train_bump | - | 1 | `0` |
| HFXT_MIXED_001 | oracle_derivatives | 1.000 | - | - | 1.08e-19 | `5.04*(x*(1-x)*(1+0.25*cos(2*pi*x))) +0.42*(sin(2*pi*x)*sin(pi*t)) +2.31*(sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x))) +1.89*(t*x*(1-x)*(1+0.25*cos(2*pi*x)))` |
| HFXT_MIXED_001 | raw_finite_difference | 0.667 | mixed_envelope_t | fourier_sin_3pi_cos_1p5pit, poly_t2 | 0.000382 | `5.29961*(x*(1-x)*(1+0.25*cos(2*pi*x))) +0.430599*(sin(2*pi*x)*sin(pi*t)) +2.28741*(sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x))) +2.09323*(t^2*x*(1-x)*(1+0.45*(x-0.5))) -0.01818*(sin(3*pi*x)*cos(1.5*pi*t))` |
| HFXT_MIXED_001 | smoothed_finite_difference | 0.889 | - | extra_const | 0.0192 | `6.35241*(x*(1-x)*(1+0.25*cos(2*pi*x))) +0.411394*(sin(2*pi*x)*sin(pi*t)) +2.65403*(sin(2.5*pi*t)*x*(1-x)*(1+0.25*cos(2*pi*x))) -0.36253*(1) +3.58309*(t*x*(1-x)*(1+0.25*cos(2*pi*x)))` |
| HFXT_MIXED_001 | nn_pinn_ad_surrogate | 0.000 | mixed_cross_sin, mixed_envelope_const, mixed_envelope_sin_2p5pit, mixed_envelope_t | extra_const, extra_sin_2pi_x, extra_x, fourier_sin_pi_sin_2pit, poly_t | 0.211 | `0.809524*(1) -0.0727736*(x) +0.394945*(t*x*(1-x)*(1+0.45*(x-0.5))) +0.0194469*(sin(pi*x)*sin(2*pi*t)) +0.00647336*(sin(2*pi*x))` |
| HFXT_MIXED_001 | joint_forward_baseline | 0.000 | mixed_cross_sin, mixed_envelope_const, mixed_envelope_sin_2p5pit, mixed_envelope_t | - | 1 | `0` |
