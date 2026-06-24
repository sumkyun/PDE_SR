# py-pde로 PDE 해와 미분값을 같이 저장하는 데이터셋 만들기

이 문서는 `py-pde`로 PDE trajectory를 풀면서 `u`, 공간 미분값(`u_x`, `u_xx` 등), PDE 우변으로 계산한 시간미분 `u_t`를 함께 저장하는 방법을 정리한다. 예시는 1D viscous Burgers equation을 기준으로 한다.

\[
 u_t = -u u_x + \nu u_{xx}
\]

## 저장 데이터 스키마

Burgers 1D 예제는 다음 배열을 `.npz`로 저장한다.

| key | 의미 | shape |
| --- | --- | --- |
| `x` | 공간 좌표 | `(nx,)` |
| `t` | 저장 시간 | `(nt,)` |
| `u` | PDE 해 | `(n_sims, nt, nx)` |
| `ux` | `py-pde` finite-difference operator로 계산한 `u_x` | `(n_sims, nt, nx)` |
| `uxx` | `py-pde` Laplacian으로 계산한 `u_xx` | `(n_sims, nt, nx)` |
| `ut` | PDE RHS에서 직접 계산한 `u_t` | `(n_sims, nt, nx)` |
| `nu` | viscosity parameter | `(n_sims,)` |

핵심은 다음 구조다.

1. custom PDE class 안에 `terms(state)` 같은 공통 계산 함수를 둔다.
2. `terms()`에서 `u`, `u_x`, `u_xx`, `u_t`를 한 번에 계산한다.
3. `evolution_rate()`는 `terms()`에서 나온 `u_t`를 `ScalarField`로 감싸 반환한다.
4. `DataTracker` callback도 같은 `terms()`를 호출해서 저장 시점마다 동일한 방식으로 미분값을 저장한다.
5. callback에 들어온 `state`는 view이므로 저장할 배열은 반드시 `copy()`한다.
6. `tracker.data`의 `list[dict]`를 `np.stack`으로 배열화하고 `np.savez_compressed`로 저장한다.

## 설치

이 저장소의 `requirements.txt`에는 이미 `py-pde`가 포함되어 있다. 단독 설치가 필요하면 다음을 사용한다.

```bash
pip install py-pde
```

## Burgers 1D 데이터셋 생성 코드

아래 코드를 `make_burgers_dataset.py`로 저장한 뒤 실행하면 된다.

```python
from pathlib import Path

import numpy as np
import pde


class Burgers1D(pde.PDEBase):
    """
    1D viscous Burgers equation:

        u_t = -u * u_x + nu * u_xx

    u, u_x, u_xx, u_t를 같은 operator 경로로 계산해 저장하기 위한
    custom py-pde PDE class.
    """

    def __init__(self, nu=0.01, bc="periodic"):
        super().__init__()
        self.nu = float(nu)
        self.bc = bc

        # grid가 정해져야 operator를 만들 수 있으므로 lazy initialization을 쓴다.
        self._grid = None
        self._dx_op = None
        self._laplace_op = None

    def _prepare_operators(self, state):
        """현재 state의 grid에 맞는 finite-difference operator를 준비한다."""
        if self._grid is not state.grid:
            self._grid = state.grid

            # 1차 공간 미분: u_x
            self._dx_op = state.grid.make_operator("d_dx", bc=self.bc)

            # 1D에서는 laplace(u) = u_xx
            self._laplace_op = state.grid.make_operator("laplace", bc=self.bc)

    def terms(self, state):
        """
        현재 state에서 u, u_x, u_xx, u_t를 numpy array로 계산한다.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                u, ux, uxx, ut, each with shape (nx,).
        """
        self._prepare_operators(state)

        u = state.data
        ux = self._dx_op(u)
        uxx = self._laplace_op(u)

        # Burgers PDE RHS == u_t
        ut = -u * ux + self.nu * uxx

        return u, ux, uxx, ut

    def evolution_rate(self, state, t=0):
        """
        py-pde solver가 매 step 호출하는 RHS 함수.
        여기서 반환하는 field가 곧 u_t다.
        """
        _, _, _, ut = self.terms(state)
        return pde.ScalarField(state.grid, data=ut)


def make_smooth_random_initial_condition(x, rng, L, n_modes=6):
    """
    Fourier mode를 랜덤하게 섞어 smooth initial condition을 만든다.
    거친 random noise는 Burgers 수치해를 불안정하게 만들 수 있다.
    """
    u0 = np.zeros_like(x, dtype=float)

    for k in range(1, n_modes + 1):
        amp_sin = rng.normal(scale=1.0 / k)
        amp_cos = rng.normal(scale=1.0 / k)

        u0 += amp_sin * np.sin(2 * np.pi * k * x / L)
        u0 += amp_cos * np.cos(2 * np.pi * k * x / L)

    u0 = u0 - u0.mean()

    max_abs = np.max(np.abs(u0))
    if max_abs > 1e-12:
        u0 = u0 / max_abs

    return u0


def simulate_one(seed, nx=128, L=2 * np.pi, nu=0.01, t_end=1.0, nt_save=101, dt=1e-3):
    """
    하나의 PDE trajectory를 생성한다.

    Returns:
        dict: x, t, u, ux, uxx, ut, nu.
    """
    rng = np.random.default_rng(seed)

    # [0, L] 구간을 nx개 cell로 나누는 periodic Cartesian grid.
    grid = pde.CartesianGrid([[0, L]], [nx], periodic=True)

    # py-pde CartesianGrid support points are cell centers.
    # grid.axes_coords[0] == (np.arange(nx) + 0.5) * L / nx
    x = np.asarray(grid.axes_coords[0], dtype=float).copy()

    u0 = make_smooth_random_initial_condition(x, rng, L=L)
    state = pde.ScalarField(grid, data=u0)

    eq = Burgers1D(nu=nu, bc="periodic")

    t_save = np.linspace(0.0, t_end, nt_save)

    def collect_snapshot(state, t):
        """
        DataTracker callback.

        state.data는 solver 내부 상태의 view이므로 저장용 배열은 copy()한다.
        """
        u, ux, uxx, ut = eq.terms(state)
        return {
            "u": u.copy(),
            "ux": ux.copy(),
            "uxx": uxx.copy(),
            "ut": ut.copy(),
        }

    tracker = pde.DataTracker(
        collect_snapshot,
        interrupts=t_save.tolist(),
    )

    # evolution_rate만 구현한 custom PDE이므로 numpy backend가 가장 안전하다.
    eq.solve(
        state,
        t_range=(0.0, t_end),
        dt=dt,
        tracker=tracker,
        backend="numpy",
    )

    u = np.stack([row["u"] for row in tracker.data], axis=0)
    ux = np.stack([row["ux"] for row in tracker.data], axis=0)
    uxx = np.stack([row["uxx"] for row in tracker.data], axis=0)
    ut = np.stack([row["ut"] for row in tracker.data], axis=0)
    t = np.asarray(tracker.times, dtype=float)

    return {
        "x": x,
        "t": t,
        "u": u,
        "ux": ux,
        "uxx": uxx,
        "ut": ut,
        "nu": np.array(nu, dtype=float),
    }


def make_dataset(
    n_sims=20,
    nx=128,
    L=2 * np.pi,
    nu=0.01,
    t_end=1.0,
    nt_save=101,
    dt=1e-3,
    out_path="burgers_1d_dataset.npz",
):
    """여러 trajectory를 만들어 하나의 compressed npz 파일로 저장한다."""
    all_u = []
    all_ux = []
    all_uxx = []
    all_ut = []
    all_nu = []

    x_ref = None
    t_ref = None

    for sim_id in range(n_sims):
        print(f"running simulation {sim_id + 1}/{n_sims}")

        result = simulate_one(
            seed=sim_id,
            nx=nx,
            L=L,
            nu=nu,
            t_end=t_end,
            nt_save=nt_save,
            dt=dt,
        )

        if x_ref is None:
            x_ref = result["x"]
            t_ref = result["t"]

        all_u.append(result["u"])
        all_ux.append(result["ux"])
        all_uxx.append(result["uxx"])
        all_ut.append(result["ut"])
        all_nu.append(result["nu"])

    U = np.stack(all_u, axis=0)
    UX = np.stack(all_ux, axis=0)
    UXX = np.stack(all_uxx, axis=0)
    UT = np.stack(all_ut, axis=0)
    NU = np.asarray(all_nu, dtype=float)

    out_path = Path(out_path)
    np.savez_compressed(
        out_path,
        x=x_ref,
        t=t_ref,
        u=U,
        ux=UX,
        uxx=UXX,
        ut=UT,
        nu=NU,
        equation="u_t = -u*u_x + nu*u_xx",
    )

    print("saved:", out_path)
    print("x shape   :", x_ref.shape)
    print("t shape   :", t_ref.shape)
    print("u shape   :", U.shape)
    print("ux shape  :", UX.shape)
    print("uxx shape :", UXX.shape)
    print("ut shape  :", UT.shape)
    print("nu shape  :", NU.shape)


if __name__ == "__main__":
    make_dataset(
        n_sims=20,
        nx=128,
        L=2 * np.pi,
        nu=0.01,
        t_end=1.0,
        nt_save=101,
        dt=1e-3,
        out_path="burgers_1d_dataset.npz",
    )
```

## 실행

```bash
python make_burgers_dataset.py
```

성공하면 대략 다음 형태가 출력된다.

```text
running simulation 1/20
running simulation 2/20
...
saved: burgers_1d_dataset.npz
x shape   : (128,)
t shape   : (101,)
u shape   : (20, 101, 128)
ux shape  : (20, 101, 128)
uxx shape : (20, 101, 128)
ut shape  : (20, 101, 128)
nu shape  : (20,)
```

## 저장된 데이터 불러오기

```python
import numpy as np

data = np.load("burgers_1d_dataset.npz")

x = data["x"]
t = data["t"]
u = data["u"]
ux = data["ux"]
uxx = data["uxx"]
ut = data["ut"]
nu = data["nu"]

print(x.shape)    # (nx,)
print(t.shape)    # (nt,)
print(u.shape)    # (n_sims, nt, nx)
print(ux.shape)
print(uxx.shape)
print(ut.shape)
```

## 학습용으로 flatten하기

symbolic regression이나 PDE discovery에 넣을 때는 모든 simulation, time, point를 한 줄씩 펼치는 경우가 많다.

```python
u_flat = u.reshape(-1)
ux_flat = ux.reshape(-1)
uxx_flat = uxx.reshape(-1)
ut_flat = ut.reshape(-1)

Theta = np.column_stack([
    np.ones_like(u_flat),
    u_flat,
    ux_flat,
    uxx_flat,
    u_flat * ux_flat,
    u_flat * uxx_flat,
    u_flat ** 2,
])

y = ut_flat

print(Theta.shape)
print(y.shape)
```

Burgers equation의 정답 library term은 주로 다음 두 항이다.

```python
u_times_uxx = uxx
nonlinear_transport = u * ux
```

정답은 다음 계수 구조다.

\[
 u_t = -1 \cdot (u u_x) + \nu \cdot u_{xx}
\]

## 코드의 핵심 포인트

### 1. `evolution_rate()`가 곧 `u_t`

`PDEBase`를 상속한 custom PDE에서는 `evolution_rate(state, t)`가 PDE 우변을 반환한다. 따라서 `terms()`에서 계산한 RHS `ut`를 `ScalarField`로 감싸 반환하면 solver가 그 값을 시간미분으로 사용한다.

```python
def evolution_rate(self, state, t=0):
    _, _, _, ut = self.terms(state)
    return pde.ScalarField(state.grid, data=ut)
```

### 2. `u_x`, `u_xx`는 같은 grid의 finite-difference operator로 계산

```python
self._dx_op = state.grid.make_operator("d_dx", bc=self.bc)
self._laplace_op = state.grid.make_operator("laplace", bc=self.bc)
```

- `d_dx`: x 방향 1차 미분.
- `laplace`: Laplacian. 1D에서는 `u_xx`와 같다.
- grid가 바뀔 때만 operator를 다시 만들도록 cache하면 반복 호출 비용을 줄일 수 있다.

### 3. `DataTracker`는 명시적 저장 시간 리스트를 받을 수 있음

```python
t_save = np.linspace(0.0, t_end, nt_save)
tracker = pde.DataTracker(collect_snapshot, interrupts=t_save.tolist())
```

`interrupts`에 숫자 하나를 주면 일정 간격 저장, list를 주면 명시된 simulation time point에서 callback을 호출한다.

### 4. 저장할 때는 `copy()` 필수

```python
return {"u": u.copy(), "ux": ux.copy(), "uxx": uxx.copy(), "ut": ut.copy()}
```

`DataTracker` callback에 전달되는 `state`는 solver 내부 상태의 view다. 저장 데이터가 이후 time step에서 덮이지 않도록 numpy array를 복사해서 반환한다.

### 5. custom PDE는 `backend="numpy"`가 안전

`PDEBase.evolution_rate()`만 Python으로 구현하면 numpy backend에서 바로 동작한다. `numba`, `jax`, `torch` 같은 backend 속도가 필요하면 py-pde가 요구하는 compiled RHS 경로(`make_evolution_rate`)를 별도로 구현해야 한다.

## 더 단순한 diffusion equation 예시

Diffusion equation은 다음처럼 시간미분이 단순하다.

\[
 u_t = D u_{xx}
\]

```python
import numpy as np
import pde

D = 0.1
nx = 128
L = 2 * np.pi
t_end = 1.0
dt = 1e-3
nt_save = 101

grid = pde.CartesianGrid([[0, L]], [nx], periodic=True)
x = np.asarray(grid.axes_coords[0], dtype=float).copy()

u0 = np.sin(x) + 0.5 * np.sin(3 * x)
state = pde.ScalarField(grid, data=u0)

eq = pde.DiffusionPDE(diffusivity=D, bc="periodic")

t_save = np.linspace(0, t_end, nt_save)


def collect(state, t):
    ux = state.gradient("periodic").data[0]
    uxx = state.laplace("periodic").data
    ut = D * uxx

    return {
        "u": state.data.copy(),
        "ux": ux.copy(),
        "uxx": uxx.copy(),
        "ut": ut.copy(),
    }


tracker = pde.DataTracker(collect, interrupts=t_save.tolist())

eq.solve(
    state,
    t_range=(0, t_end),
    dt=dt,
    tracker=tracker,
)

u = np.stack([r["u"] for r in tracker.data])
ux = np.stack([r["ux"] for r in tracker.data])
uxx = np.stack([r["uxx"] for r in tracker.data])
ut = np.stack([r["ut"] for r in tracker.data])
t = np.asarray(tracker.times)

np.savez_compressed(
    "diffusion_1d_dataset.npz",
    x=x,
    t=t,
    u=u,
    ux=ux,
    uxx=uxx,
    ut=ut,
    D=D,
)
```

## 2D scalar field일 때 shape

2D scalar field라면 gradient는 각 축 성분을 첫 번째 차원에 둔다.

```python
grad = state.gradient(bc).data
ux = grad[0]   # shape: (nx, ny)
uy = grad[1]   # shape: (nx, ny)

lap = state.laplace(bc).data  # shape: (nx, ny)
```

`lap`은 다음 합이다.

\[
 \Delta u = u_{xx} + u_{yy}
\]

개별 `u_xx`, `u_yy`가 꼭 필요하면 현재 grid에서 지원하는 operator 이름을 먼저 확인한다.

```python
print(grid.operators)
```

그 뒤 `grid.make_operator(...)`로 grid-specific operator를 만든다. 예를 들어 1D/Cartesian 계열에서는 `d_dx` 같은 단일 축 derivative operator가 지원된다.

## 품질 체크리스트

- `t_save`에 `0.0`이 포함되어 초기조건 snapshot도 저장되는지 확인한다.
- `nt_save`, `dt`, `nu`, 초기조건 amplitude가 CFL/안정성 관점에서 너무 공격적이지 않은지 확인한다.
- PDE RHS로 저장한 `ut`와 numerical finite difference `(u[t+1] - u[t]) / dt_save`는 같은 의미가 아니다. 학습 타깃으로는 보통 RHS `ut`가 더 clean하다.
- `periodic=True` grid를 쓰면 boundary condition도 `bc="periodic"`로 맞춘다.
- 다차원/비주기 boundary에서는 `bc`를 명시적으로 관리하고 저장 스키마에 boundary 설정도 같이 남긴다.

## 근거 자료

- py-pde GitHub README: `py-pde`는 finite difference 기반 differential operator를 제공하고 `pip install py-pde`로 설치 가능하다고 안내한다. <https://github.com/zwicker-group/py-pde>
- `PDEBase` reference: custom PDE는 `PDEBase`를 상속하고 `evolution_rate()`로 RHS field를 구현한다. <https://py-pde.readthedocs.io/en/latest/packages/pde.pdes.base.html>
- Advanced usage: `grid.make_operator(...)`, `d_dx` 같은 single-axis derivative operator, `GridClass.operators` 확인 방법. <https://py-pde.readthedocs.io/en/latest/manual/advanced_usage.html>
- DataTracker reference: callback으로 custom data를 저장하고, callback state는 view라 저장하려면 copy가 필요하다. <https://py-pde.readthedocs.io/en/latest/packages/pde.trackers.trackers.html>
- Basic usage: `ScalarField.laplace()`는 `ScalarField`, `ScalarField.gradient()`는 `VectorField`를 반환한다. <https://py-pde.readthedocs.io/en/latest/manual/basic_usage.html>
