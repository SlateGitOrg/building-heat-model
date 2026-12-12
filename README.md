# building-heat-model

[![CI](https://github.com/SlateGitOrg/building-heat-model/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/building-heat-model/actions/workflows/ci.yml)

![building-heat-model](assets/hero.png)

A grey-box zone thermal model for building heating. It keeps an RC energy balance as the model structure and trains a small neural network only for the heat gains nobody measures (sun through glazing, occupants). The grey-box and RC-only models follow RK4 integration of the energy balance, implemented in PyTorch and differentiable end to end, and all three models are trained by multiple shooting on 24-hour windows. The GRU has no integrator. All data is synthetic, produced by a seeded simulator whose true parameters are known, so recovery can be checked.

## The problem

A controls engineer adding model-predictive control to the heating of a commercial building needs a zone model that predicts indoor temperature a day ahead, including under conditions the building has not recently seen. A physics-only RC model misses unmetered gains, so it is biased every afternoon. A black-box recurrent model fits last month and then fails in a cold snap or after a boiler trip. It can also predict that more heat lowers the temperature, which breaks the optimiser it feeds.

The grey-box model learns only the missing gain, so R and C stay identifiable and the sign of the heating effect is guaranteed by construction.

## How it works

```mermaid
flowchart LR
    SIM["Simulator<br/>weather, gains,<br/>controlled heating"] --> DATA["10 weeks at 15 min<br/>train 1-8, val 9,<br/>cold snap + outage 10"]
    DATA --> WIN["24 h windows<br/>start from measured T"]
    WIN --> RC["RCOnly<br/>g = 0"]
    WIN --> GB["GreyBox<br/>RC + g(features)"]
    WIN --> GRU["BlackBoxGRU<br/>no physics, no integrator"]
    RC --> RK["RK4 energy balance<br/>(closed form)"]
    GB --> RK
    RK --> FIT["Multiple-shooting fit<br/>Adam, early stopping"]
    GRU --> FIT
    FIT --> EV["Evaluation<br/>parameter recovery,<br/>out-of-range rollouts,<br/>heating-sign check"]
    EV --> WI["What-if<br/>setpoint schedules"]
```

The ground truth is a 1R1C zone (R = 2.5 K/kW, C = 12 kWh/K, tau = 30 h) with a 12 kW heater, solar gain peaking near 3 kW and 1.5 kW of weekday occupancy gain, observed with 0.1 C sensor noise. Weeks 1-8 train, week 9 validates, and week 10 is a cold snap 8 C colder than anything in training, with a 10-hour boiler trip.

The model is dT/dt = (T_out - T)/(R C) + Q/C + g(features)/C. R and C are softplus of learned values with lower bounds, so they stay positive and h = dt/(R C) stays inside RK4's stability region. There, dT(t+dt)/dQ(t) = (dt/C)(1 - h/2 + h^2/6 - h^3/24) > 0 for any learned weights. g is an MLP of hour-of-day sin/cos, irradiance and an occupancy flag, passed through softplus so it is non-negative.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # on Linux CI use: --extra-index-url https://download.pytorch.org/whl/cpu
building-heat-model simulate
building-heat-model fit --model greybox
building-heat-model report
building-heat-model whatif
python scripts/demo.py           # every table below
pytest -q
```

`report` and `whatif` fit the models on first use; pass `--checkpoints DIR` to save the weights and reuse them.

## Example output

Output of `python scripts/demo.py` (seed 0, CPU, float64):

```text
6720 steps at 15 min = 10 weeks
  week   T_out min T_out mean  heating kWh  outage h
  1            3.4        7.6        643.6       0.0
  2            1.8        6.9        703.7       0.0
  3            2.8        7.3        663.8       0.0
  4            2.6        6.5        713.6       0.0
  5            2.2        6.8        710.6       0.0
  6            3.0        7.3        668.4       0.0
  7            2.8        7.1        684.7       0.0
  8            2.8        6.7        704.4       0.0
  9            2.3        6.3        751.9       0.0
  10          -6.2        0.4       1081.7      10.0

Parameter recovery (truth vs fitted)
  model             R (K/kW)   C (kWh/K)   gain corr
  truth                2.500      12.000       1.000
  grey-box             2.521      11.981       0.996
  RC only              3.010      13.322         n/a

24-hour-ahead rollout RMSE (C)
  model          train wk1-8   val wk9  cold wk10  outage day
  grey-box             0.083     0.091      0.078       0.108
  RC only              0.427     0.432      0.553       0.501
  black-box GRU        0.036     0.048      0.708       1.814

Heating-sign check: share of random states with dT(t+dt)/dQ(t) <= 0
  grey-box          0 / 1000  (0.0 %)  min slope +0.02078 K/kW
  RC only           0 / 1000  (0.0 %)  min slope +0.01871 K/kW
  black-box GRU    52 / 1000  (5.2 %)  min slope -0.01238 K/kW

What-if over the validation week (model rollout, controller in the loop)
  schedule          heating kWh   comfort violation h
  constant 21 C           868.1                  0.00
  setback 16 C            655.8                  3.50
  energy saved by setback 16 C: 212.4 kWh
```

What the RMSE table measures: each cell is a 24-hour-ahead rollout from the measured (noisy) 00:00 temperature, scored against the simulator's noise-free temperature. The `train wk1-8` column pools only seven 00:00 windows per week (56 rollouts), not every training window. `val wk9` is also the set that picks the early-stopping epoch, so it is not a held-out score; the out-of-range evidence is the `cold wk10` and `outage day` columns, which no fit ever sees.

The grey-box recovers R and C to within 1 % and its gain tracks the true solar plus occupancy gain with correlation 0.996. In the cold-snap week it stays within about 0.1 C, while the GRU, which is the most accurate model on the weeks it trained on, is about 17 times worse on the outage day. About 5 % of random states give the GRU a negative heating slope.

## Design decisions

- **Learn the gain, not the dynamics.** The network sees only time-of-day, irradiance and occupancy, never the temperature, so it cannot absorb the thermal dynamics. The cost is that the model cannot represent gains driven by inputs it was not given.
- **RK4 with a floor on R and C.** Bounding R.C below keeps h in RK4's stability region, which turns the heating-sign property from an empirical hope into a proof. The cost is that very fast zones are outside the model's range.
- **Multiple shooting on 24-hour windows from the measured temperature.** Short windows keep gradients well behaved and match the forecast horizon, but windows start from a noisy reading, so a little measurement error enters every rollout.
- **Closed-form RK4 for the linear balance.** `GreyBox.forward` does not loop over `rk4_step`. Because the energy balance is linear in T with inputs held constant per step, RK4 reduces exactly to y' = p y + dt s F, and `ode.integrate_linear` unrolls that recurrence into one matmul. Tests check it equals the stepwise RK4 (`integrate`/`rk4_step`) to 1e-10, and `step` (used by `whatif`) calls `rk4_step` directly. The cost is an (L+1) x L weight matrix per call, so it suits 24-hour (96-step) windows but its memory and time grow as L^2 and it is not meant for long windows; use `integrate` there.
- **Zero-order-hold inputs.** Exogenous series are 15-minute samples, so holding them constant within a step matches how the simulator and a real building management system report them.
- **Float64 and deterministic algorithms.** Two fits with the same seed give identical parameters, at some speed cost versus float32.
- **The RC-only model is part of the evidence.** It shows that the physics alone is biased (R and C drift to compensate for the missing gain), so the gain network is doing necessary work.

## Testing

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
```

67 tests. They check that RK4 matches exp(-t/tau) to 1e-8 and cuts error by about 16 when the step is halved, that the simulator closes 63.2 % of the gap after one tau, that the controller holds occupied hours within 0.5 C, that the grey-box recovers R and C within 15 % with gain correlation of at least 0.9, that RC-only is at least 30 % worse on validation, that the heating slope is positive in 1,000 random states, that the outage-day RMSE is at most 0.5 C for the grey-box and at least twice that for the GRU, that same-seed fits are identical, and that what-if energy equals sum(Q.dt). The suite takes about 20 to 25 s of CPU time (user + sys, CPU-only torch, measured on a heavily loaded machine); wall time is that plus whatever the machine is doing else, so it is longer under load.

## Project layout

```text
src/building_heat_model/
  sim.py        seeded building simulator
  data.py       dataset container, week slicing, constants
  ode.py        differentiable RK4 integrator
  models.py     GreyBox, RCOnly, BlackBoxGRU
  fit.py        multiple-shooting training, early stopping
  evaluate.py   rollouts, parameter recovery, heating-sign check
  whatif.py     setpoint-schedule comparison
  cli.py        building-heat-model command
scripts/demo.py
tests/
```

## License

MIT. See [LICENSE](LICENSE).
