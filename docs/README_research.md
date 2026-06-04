# PDESR — 무엇이 주어졌고 무엇을 찾는가

`data/json/ID_01.json` 기준.

## 주어진 것 (Given)

- **지배식** (`equation`): 알려진 1D 열방정식
  ```
  u_t = α·u_xx + β·u + γ·f(x)
  ```
- **계수** (`parameters`): `α=0.01`, `β=0.03`, `γ=0.02`
- **경계조건 형태** (Robin, `description`):
  ```
  s·u_x + λ·u = g     (양 끝)
  ```
  계수 `s_left=s_right=1`, `λ_left=λ_right=1`
- **해 데이터** `u(t,x)`: `data/2D/ID_01.csv` (t∈[0,1]), `data/2D/ID_01_ood.csv` (t∈[0,10])

## 찾을 것 (To find)

- **f(x)** : forcing 함수 (`equation`의 미지 항)
- **g** : 경계상수 `g_left`, `g_right`

> 정답은 JSON에 들어있어 평가에만 쓴다 — `f`(`f`/`forcing_term` 필드),
> `g_left=g_right=1.43526`(`parameters`).
