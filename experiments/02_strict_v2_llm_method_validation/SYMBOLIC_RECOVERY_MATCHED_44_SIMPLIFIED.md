# strict_v2 coarse symbol-set match 44개: 계산된 계수 형태

- 기준 run: `blind_family_mdl_lam0.75` sparse/MDL sweep
- 산출물: `outputs/strict_v2_symbolic_hypothesis_sweep_20260609/symbolic_hypothesis_sweep/rows.json`
- 주의: 아래 44개는 LLM 제안이 아니다. LLM `shape_v2_all_screen3`의 coarse symbol-set match는 1개뿐이다.
- 수치는 소수 둘째 자리로 반올림했다.
- `TRUE`는 `generation.scaled_f_expr`의 바깥 scalar 곱을 실제 계산해서 적었다.
- `PRED`는 sparse/MDL의 fitted coefficient를 basis에 곱한 형태로 적었다.

## 왜 이렇게 단순해 보이나

44개가 단순해 보이는 것은 정상이다. 이 목록은 전체 benchmark 대표 샘플이 아니라, coarse symbol-set이 정확히 맞은 쉬운 subset만 모은 것이다.

- 전체 strict_v2는 200개지만 unique original forcing 식은 `169`개다.
- 같은 forcing 식이 반복된 그룹은 `30`개이고, 그 반복 그룹에 들어간 row는 `61`개다. heat/wave가 같은 forcing candidate를 공유하는 경우가 많다.
- coarse 기준은 `single_gaussian`과 `multi_gaussian`을 둘 다 `gaussian`으로 뭉개고, center/width/계수 차이도 보지 않는다.
- 따라서 아래 44개에는 polynomial, single localized product, single Gaussian처럼 맞기 쉬운 구조가 과대표집된다.
- 반대로 `mixed_bump_fourier`, `mixed_all`, 복합 Gaussian/Fourier 혼합은 coarse exact match에 거의 안 들어왔다.

전체 candidate family 분포:

| family | count |
|---|---:|
| `curated_fourier_robin` | 3 |
| `fourier_high` | 8 |
| `fourier_low` | 26 |
| `localized_oscillation` | 28 |
| `mixed_all` | 23 |
| `mixed_bump_fourier` | 20 |
| `mixed_fourier_poly` | 30 |
| `multi_gaussian` | 12 |
| `polynomial` | 20 |
| `rational` | 16 |
| `single_gaussian` | 11 |
| `smooth_step` | 3 |

44개 matched subset family 분포:

| family | matched count |
|---|---:|
| `fourier_low` | 4 |
| `localized_oscillation` | 20 |
| `multi_gaussian` | 3 |
| `polynomial` | 10 |
| `rational` | 1 |
| `single_gaussian` | 6 |

## 44개 목록

### 1. `HBENCH_STRICT_V2_035` — `single_gaussian`

- NMSE: `0.01`
- symbols: `gaussian`
- TRUE: `-9.27*exp(-(((x - 0.13)/0.19)^2))`
- PRED: `-8.99*exp(-(((x0 - 0.15)/0.20)^2))`

### 2. `HBENCH_STRICT_V2_044` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_sin_7`
- TRUE: `-63.17*exp(-(((x - 0.20)/0.20)^2))*sin(7*pi*x)`
- PRED: `-62.85*sin(7*pi*x0)*exp(-(((x0 - 0.20)/0.20)^2))`

### 3. `HBENCH_STRICT_V2_056` — `localized_oscillation`

- NMSE: `0.02`
- symbols: `localized_cos_4`
- TRUE: `29.59*exp(-(((x - 0.67)/0.14)^2))*cos(4*pi*x)`
- PRED: `26.46*cos(4*pi*x0)*exp(-(((x0 - 0.70)/0.16)^2))`

### 4. `HBENCH_STRICT_V2_098` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2`
- TRUE: `-45.41*(x - 0.50)^2`
- PRED: `-45.41*(x0 - 0.50)^2`

### 5. `HBENCH_STRICT_V2_100` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_sin_5`
- TRUE: `63.83*exp(-(((x - 0.20)/0.13)^2))*sin(5*pi*x)`
- PRED: `63.80*sin(5*pi*x0)*exp(-(((x0 - 0.20)/0.13)^2))`

### 6. `HBENCH_STRICT_V2_121` — `multi_gaussian`

- NMSE: `0.02`
- symbols: `gaussian`
- TRUE: `-1.89*exp(-(((x - 0.82)/0.05)^2)) - 3.91*exp(-(((x - 0.72)/0.21)^2))`
- PRED: `-4.53*exp(-(((x0 - 0.75)/0.20)^2))`

### 7. `HBENCH_STRICT_V2_125` — `rational`

- NMSE: `0.00`
- symbols: `poly_1, rational`
- TRUE: `-37.87*1/(1 + 66.44*(x - 0.15)^2) + 4.66*1/(1 + 87.51*(x - 0.48)^2)`
- PRED: `-37.95*1/(1 + 70.00*(x0 - 0.15)^2) + 4.59*1/(1 + 120.00*(x0 - 0.50)^2)`

### 8. `HBENCH_STRICT_V2_130` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2, poly_3, poly_4, poly_5`
- TRUE: `-70.28*(x - 0.50) - 44.23*(x - 0.50)^2 + 17.15*(x - 0.50)^3 + 93.94*(x - 0.50)^4 - 77.82*(x - 0.50)^5`
- PRED: `-70.28*(x0 - 0.50) - 44.23*(x0 - 0.50)^2 + 93.94*(x0 - 0.50)^4 - 77.82*(x0 - 0.50)^5 + 17.15*(x0 - 0.50)^3`

### 9. `HBENCH_STRICT_V2_172` — `fourier_low`

- NMSE: `0.00`
- symbols: `sin_2, sin_3`
- TRUE: `1.61*sin(2*pi*x) - 11.51*sin(3*pi*x)`
- PRED: `-11.51*sin(3*pi*x0) + 1.61*sin(2*pi*x0)`

### 10. `HBENCH_STRICT_V2_224` — `single_gaussian`

- NMSE: `0.00`
- symbols: `gaussian`
- TRUE: `12.99*exp(-(((x - 0.55)/0.11)^2))`
- PRED: `13.49*exp(-(((x0 - 0.55)/0.10)^2))`

### 11. `HBENCH_STRICT_V2_262` — `single_gaussian`

- NMSE: `0.00`
- symbols: `gaussian`
- TRUE: `-38.88*exp(-(((x - 0.52)/0.11)^2))`
- PRED: `-39.42*exp(-(((x0 - 0.50)/0.13)^2)) + 9.78*exp(-(((x0 - 0.40)/0.06)^2))`

### 12. `HBENCH_STRICT_V2_297` — `single_gaussian`

- NMSE: `0.00`
- symbols: `gaussian`
- TRUE: `-33.95*exp(-(((x - 0.82)/0.18)^2))`
- PRED: `-35.06*exp(-(((x0 - 0.85)/0.20)^2)) + 8.16*exp(-(((x0 - 0.95)/0.06)^2))`

### 13. `HBENCH_STRICT_V2_382` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_cos_6`
- TRUE: `49.10*exp(-(((x - 0.31)/0.23)^2))*cos(6*pi*x)`
- PRED: `46.66*cos(6*pi*x0)*exp(-(((x0 - 0.30)/0.25)^2))`

### 14. `HBENCH_STRICT_V2_389` — `multi_gaussian`

- NMSE: `0.09`
- symbols: `gaussian`
- TRUE: `-1.75*exp(-(((x - 0.18)/0.18)^2)) - 36.11*exp(-(((x - 0.57)/0.07)^2))`
- PRED: `-32.36*exp(-(((x0 - 0.55)/0.08)^2))`

### 15. `HBENCH_STRICT_V2_407` — `single_gaussian`

- NMSE: `0.00`
- symbols: `gaussian`
- TRUE: `14.41*exp(-(((x - 0.15)/0.17)^2))`
- PRED: `14.83*exp(-(((x0 - 0.15)/0.16)^2))`

### 16. `HBENCH_STRICT_V2_419` — `multi_gaussian`

- NMSE: `0.15`
- symbols: `gaussian`
- TRUE: `23.60*exp(-(((x - 0.23)/0.06)^2)) + 5.62*exp(-(((x - 0.70)/0.08)^2))`
- PRED: `19.95*exp(-(((x0 - 0.25)/0.08)^2))`

### 17. `HBENCH_STRICT_V2_433` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_3, poly_4, poly_5`
- TRUE: `-32.92*(x - 0.50) + 9.09*(x - 0.50)^3 + 18.92*(x - 0.50)^4 - 13.19*(x - 0.50)^5`
- PRED: `-32.92*(x0 - 0.50) + 18.92*(x0 - 0.50)^4 - 13.19*(x0 - 0.50)^5 + 9.09*(x0 - 0.50)^3`

### 18. `HBENCH_STRICT_V2_479` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2, poly_3, poly_4, poly_5`
- TRUE: `-56.71*(x - 0.50) - 42.72*(x - 0.50)^2 + 10.93*(x - 0.50)^3 + 23.10*(x - 0.50)^4 - 13.17*(x - 0.50)^5`
- PRED: `-56.71*(x0 - 0.50) - 42.72*(x0 - 0.50)^2 - 13.17*(x0 - 0.50)^5 + 23.10*(x0 - 0.50)^4 + 10.93*(x0 - 0.50)^3`

### 19. `HBENCH_STRICT_V2_482` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_cos_3`
- TRUE: `-26.40*exp(-(((x - 0.21)/0.24)^2))*cos(3*pi*x)`
- PRED: `-26.71*cos(3*pi*x0)*exp(-(((x0 - 0.20)/0.25)^2)) + 1.46*cos(3*pi*x0)*exp(-(((x0 - 0.05)/0.10)^2))`

### 20. `HBENCH_STRICT_V2_494` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2, poly_3, poly_4, poly_5`
- TRUE: `-9.22 - 6.54*(x - 0.50)^2 - 2.72*(x - 0.50)^3 - 5.60*(x - 0.50)^4 + 3.36*(x - 0.50)^5`
- PRED: `-9.22 - 5.60*(x0 - 0.50)^4 - 2.72*(x0 - 0.50)^3 - 6.54*(x0 - 0.50)^2 + 3.36*(x0 - 0.50)^5`

### 21. `WBENCH_STRICT_V2_044` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_sin_7`
- TRUE: `-63.17*exp(-(((x - 0.20)/0.20)^2))*sin(7*pi*x)`
- PRED: `-62.85*sin(7*pi*x0)*exp(-(((x0 - 0.20)/0.20)^2))`

### 22. `WBENCH_STRICT_V2_056` — `localized_oscillation`

- NMSE: `0.02`
- symbols: `localized_cos_4`
- TRUE: `29.59*exp(-(((x - 0.67)/0.14)^2))*cos(4*pi*x)`
- PRED: `26.46*cos(4*pi*x0)*exp(-(((x0 - 0.70)/0.16)^2))`

### 23. `WBENCH_STRICT_V2_100` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_sin_5`
- TRUE: `63.83*exp(-(((x - 0.20)/0.13)^2))*sin(5*pi*x)`
- PRED: `63.80*sin(5*pi*x0)*exp(-(((x0 - 0.20)/0.13)^2))`

### 24. `WBENCH_STRICT_V2_1007` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_cos_5`
- TRUE: `-60.38*exp(-(((x - 0.68)/0.21)^2))*cos(5*pi*x)`
- PRED: `-61.92*cos(5*pi*x0)*exp(-(((x0 - 0.70)/0.20)^2))`

### 25. `WBENCH_STRICT_V2_1084` — `fourier_low`

- NMSE: `0.00`
- symbols: `cos_2, sin_2`
- TRUE: `29.54*sin(2*pi*x) - 5.25*cos(2*pi*x)`
- PRED: `29.54*sin(2*pi*x0) - 5.25*cos(2*pi*x0)`

### 26. `WBENCH_STRICT_V2_1111` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2, poly_3, poly_5`
- TRUE: `-56.17*(x - 0.50) - 51.63*(x - 0.50)^2 - 5.36*(x - 0.50)^3 + 19.50*(x - 0.50)^5`
- PRED: `-56.17*(x0 - 0.50) - 51.63*(x0 - 0.50)^2 + 19.50*(x0 - 0.50)^5 - 5.36*(x0 - 0.50)^3`

### 27. `WBENCH_STRICT_V2_1129` — `fourier_low`

- NMSE: `0.00`
- symbols: `cos_2, cos_4, sin_2, sin_4`
- TRUE: `-4.47*sin(2*pi*x) + 4.96*cos(2*pi*x) - 14.56*sin(4*pi*x) + 21.04*cos(4*pi*x)`
- PRED: `21.04*cos(4*pi*x0) - 14.56*sin(4*pi*x0) + 4.96*cos(2*pi*x0) - 4.47*sin(2*pi*x0)`

### 28. `WBENCH_STRICT_V2_1309` — `localized_oscillation`

- NMSE: `0.04`
- symbols: `localized_cos_6`
- TRUE: `59.82*exp(-(((x - 0.23)/0.10)^2))*cos(6*pi*x)`
- PRED: `60.08*cos(6*pi*x0)*exp(-(((x0 - 0.25)/0.10)^2))`

### 29. `WBENCH_STRICT_V2_1602` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_cos_2`
- TRUE: `74.06*exp(-(((x - 0.80)/0.15)^2))*cos(2*pi*x)`
- PRED: `69.11*cos(2*pi*x0)*exp(-(((x0 - 0.80)/0.16)^2))`

### 30. `WBENCH_STRICT_V2_1677` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_sin_7`
- TRUE: `-23.83*exp(-(((x - 0.16)/0.26)^2))*sin(7*pi*x)`
- PRED: `-24.31*sin(7*pi*x0)*exp(-(((x0 - 0.15)/0.25)^2))`

### 31. `WBENCH_STRICT_V2_172` — `fourier_low`

- NMSE: `0.00`
- symbols: `sin_2, sin_3`
- TRUE: `1.61*sin(2*pi*x) - 11.51*sin(3*pi*x)`
- PRED: `-11.51*sin(3*pi*x0) + 1.61*sin(2*pi*x0)`

### 32. `WBENCH_STRICT_V2_1721` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_cos_5`
- TRUE: `-33.31*exp(-(((x - 0.50)/0.16)^2))*cos(5*pi*x)`
- PRED: `-32.65*cos(5*pi*x0)*exp(-(((x0 - 0.50)/0.16)^2))`

### 33. `WBENCH_STRICT_V2_1877` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2`
- TRUE: `-42.14*(x - 0.50) - 40.69*(x - 0.50)^2`
- PRED: `-42.14*(x0 - 0.50) - 40.69*(x0 - 0.50)^2`

### 34. `WBENCH_STRICT_V2_1882` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_sin_7`
- TRUE: `31.28*exp(-(((x - 0.66)/0.14)^2))*sin(7*pi*x)`
- PRED: `32.42*sin(7*pi*x0)*exp(-(((x0 - 0.65)/0.13)^2))`

### 35. `WBENCH_STRICT_V2_1988` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_sin_7`
- TRUE: `30.61*exp(-(((x - 0.78)/0.17)^2))*sin(7*pi*x)`
- PRED: `31.37*sin(7*pi*x0)*exp(-(((x0 - 0.80)/0.16)^2))`

### 36. `WBENCH_STRICT_V2_2094` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_cos_4`
- TRUE: `59.09*exp(-(((x - 0.77)/0.23)^2))*cos(4*pi*x)`
- PRED: `58.35*cos(4*pi*x0)*exp(-(((x0 - 0.80)/0.25)^2))`

### 37. `WBENCH_STRICT_V2_2145` — `localized_oscillation`

- NMSE: `0.02`
- symbols: `localized_sin_7`
- TRUE: `-32.84*exp(-(((x - 0.58)/0.15)^2))*sin(7*pi*x)`
- PRED: `-31.22*sin(7*pi*x0)*exp(-(((x0 - 0.60)/0.16)^2))`

### 38. `WBENCH_STRICT_V2_224` — `single_gaussian`

- NMSE: `0.00`
- symbols: `gaussian`
- TRUE: `12.99*exp(-(((x - 0.55)/0.11)^2))`
- PRED: `13.49*exp(-(((x0 - 0.55)/0.10)^2))`

### 39. `WBENCH_STRICT_V2_382` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_cos_6`
- TRUE: `49.10*exp(-(((x - 0.31)/0.23)^2))*cos(6*pi*x)`
- PRED: `46.66*cos(6*pi*x0)*exp(-(((x0 - 0.30)/0.25)^2))`

### 40. `WBENCH_STRICT_V2_479` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2, poly_3, poly_4, poly_5`
- TRUE: `-56.71*(x - 0.50) - 42.72*(x - 0.50)^2 + 10.93*(x - 0.50)^3 + 23.10*(x - 0.50)^4 - 13.17*(x - 0.50)^5`
- PRED: `-56.71*(x0 - 0.50) - 42.72*(x0 - 0.50)^2 - 13.17*(x0 - 0.50)^5 + 23.10*(x0 - 0.50)^4 + 10.93*(x0 - 0.50)^3`

### 41. `WBENCH_STRICT_V2_631` — `localized_oscillation`

- NMSE: `0.01`
- symbols: `localized_sin_6`
- TRUE: `30.40*exp(-(((x - 0.71)/0.15)^2))*sin(6*pi*x)`
- PRED: `29.72*sin(6*pi*x0)*exp(-(((x0 - 0.70)/0.16)^2))`

### 42. `WBENCH_STRICT_V2_671` — `localized_oscillation`

- NMSE: `0.00`
- symbols: `localized_sin_8`
- TRUE: `-60.14*exp(-(((x - 0.66)/0.21)^2))*sin(8*pi*x)`
- PRED: `-60.98*sin(8*pi*x0)*exp(-(((x0 - 0.65)/0.20)^2))`

### 43. `WBENCH_STRICT_V2_769` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_2, poly_3, poly_4, poly_5`
- TRUE: `-15.19*(x - 0.50) + 7.61*(x - 0.50)^2 - 12.43*(x - 0.50)^3 + 9.04*(x - 0.50)^4 + 9.63*(x - 0.50)^5`
- PRED: `-15.19*(x0 - 0.50) + 7.61*(x0 - 0.50)^2 + 9.63*(x0 - 0.50)^5 + 9.04*(x0 - 0.50)^4 - 12.43*(x0 - 0.50)^3`

### 44. `WBENCH_STRICT_V2_976` — `polynomial`

- NMSE: `0.00`
- symbols: `poly_1, poly_3, poly_4, poly_5`
- TRUE: `23.31*(x - 0.50) + 12.93*(x - 0.50)^3 + 13.08*(x - 0.50)^4 - 5.40*(x - 0.50)^5`
- PRED: `23.31*(x0 - 0.50) + 13.08*(x0 - 0.50)^4 - 5.40*(x0 - 0.50)^5 + 12.93*(x0 - 0.50)^3`
