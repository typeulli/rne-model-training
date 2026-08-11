# 하이퍼파라미터 — 저장된 체크포인트 전부를 레시피별로

`checkpoints/` 아래 76개 `.pt`에 대해 **학습에 실제로 쓰인 하이퍼파라미터**를 복원하고, 설정이
완전히 같은 것끼리 묶었다. 22개 레시피가 76개를 덮고, 그중 상위 두 개가 절반(37개)이다.

한 그룹 안의 런들은 하이퍼파라미터가 동일하다. 갈리는 것은 모델 구조나 데이터셋 · 창 설정뿐이고,
그건 런 이름 뒤에 태그로 붙어 있다.

## 이 숫자들의 출처

체크포인트 자체에는 CLI 설정이 저장되지 않는다. 대신 각 모델의 `train.py`가 마지막에
`writer.add_hparams(...)`를 호출해 실제로 쓰인 값을 TensorBoard 이벤트 파일에 남긴다.

| 소스 | 여기서 온 값 | 비고 |
|---|---|---|
| `runs/<run>/**/events.out.tfevents.*` | optimizer, lr, iterations / epochs x steps, batch, hidden, activation, latent_dim, sensors, 손실 가중치 | 86개 런 중 84개에 기록됨 |
| `checkpoints/<model>/<run>.pt` | architecture, bounds, val_rmse, step, 물리 · 데이터 파라미터 (`cede_window`, `radius`, `dark_tau` …) | 76개 전부 |
| `models/<model>/train.py` | 로깅되지 않은 항목의 argparse 기본값 (seed, val-fraction 등) | 아래 '모든 런에 공통' |

`--optimizer`와 `--activation`은 파서에 도중에 추가된 인자라, 그 이전 런들은 두 값을 기록하지
않았다. 로그가 빈 자리는 각각 `adam`과 `silu`(기본값)로 채워 묶었다 — 그러지 않으면 같은
레시피가 셋으로 쪼개진다.

`val RMSE`는 각 `.pt`에 저장된 값을 그대로 옮긴 것이다. [`RESULTS.md`](RESULTS.md)가 지적하듯
런마다 검증 셋이 달라 **저장된 값끼리는 비교가 성립하지 않는다**. 여기 실은 이유는 레시피 안에서
어느 런이 어느 자리에 있었는지를 표시하기 위해서다. 모델 사이의 비교는 `RESULTS.md`의 공통 셋
측정값을 봐야 한다.

`params`는 저장된 state dict의 모든 텐서 원소 수라, 정규화 버퍼(`input_mean` · `input_scale` ·
`temperature_offset` · `temperature_scale`)를 포함한다. 학습 가능한 파라미터만 세는
`RESULTS.md`보다 모델당 10 안팎 크다.

## 모든 런에 공통

| 항목 | 값 | 비고 |
|---|---|---|
| `--seed` | 42 | `-s1/-s2/-s3` 태그가 붙은 런만 예외 |
| `--val-fraction` | 0.1 | 행 단위 분할, 시드 고정 |
| LR 스케줄 | `CosineAnnealingLR` | `T_max` = 전체 스텝 수. L-BFGS 런은 스케줄 없음 |
| 그래디언트 클리핑 | `max_norm` 1.0 | 모든 supervised MSE 루프 |
| 주위 온도 | 298.0 K | 출력 센터링 기준 |
| dtype | float32 | `--double` 미사용 |
| Adam 기본 LR | 1e-3 | DeepONet 계열(`_pathdon`)만 3e-4 |
| L-BFGS 기본 LR | 1.0 | `history` 100, `max_iter` 20 |

## 런 이름 해독

그룹 안에서 런을 가르는 것은 대부분 하이퍼파라미터가 아니라 데이터셋과 창 설정이다.

| 태그 | 뜻 | 대응 플래그 / 경로 |
|---|---|---|
| `64x3` · `256x4` · `128x3` | 은닉층 폭 x 개수 | `--hidden` |
| `175W` | 7개 파워 대신 175 W 단일 파워 코퍼스 | `--data-dir data/train_175W` |
| `snap0.1` | 스냅샷 간격 0.4 s → 0.1 s 데이터셋 | `--data-dir data/…_snap0.1` |
| `ex1` · `ex2` | 앞쪽 1개 / 2개 시점을 학습 전에 제거 | `--exclude 1 \| 2` |
| `ceded` | cpkmlp 패치가 덮을 창을 코퍼스에서 제외 | `--cede-from <ckpt>` · `--cede-radius` |
| `beam` | 빔 근방 노드만 남긴 cpkmlp 데이터셋 | `--radius` (2.5 mm) |
| `circle` | 창 모양을 정사각형에서 원으로 | `--shape circle` |
| `larger` | 창 반경 2.5 mm → 3.25 mm | `--radius 0.00325` |
| `sigmoid` | 은닉층 활성함수 교체 | `--activation sigmoid` |
| `lbfgs-warm` | Adam 체크포인트에서 웜스타트해 L-BFGS로 이어붙임 | `--optimizer lbfgs --init-from` |
| `s1` · `s2` · `s3` | 같은 설정 시드 반복 (노이즈 바닥 측정용) | `--seed` |
| `ablation` | fmlp의 빔 추종 위상 정렬 해제 | `--no-derotate` |
| `r…` · `s…` | 모델 이름 접두사: retouched / slewed 전처리 포함 | `--dark-tau` · `--slew-tau` |

---

# 레시피 그룹

소속 런 수 내림차순.

## R01 — DeepONet, 전체 시계열 출력 (`*fdon`) · 19 runs

```
optimizer  adam        iterations  140,000     latent_dim  16
lr         3e-4        batch       4,104       sensors     64
hidden     (64, 64, 64)   activation  silu     holdout     175 W
```

| 체크포인트 | gate | 창 / 전처리 | params | val RMSE | holdout |
|---|---|---|---:|---:|---:|
| `rsjfdon-64x3-ceded-larger-20260806-165200` | moving_source | cede r=3.25 mm · retouched · slewed | 85,870 | 1.576 | 1.506 |
| `rsjfdon-64x3-ceded-circle-larger-20260807-103901` | moving_source | cede r=3.25 mm, 원형 · retouched · slewed | 85,870 | 1.822 | 1.729 |
| `rsjfdon-64x3-ceded-20260806-151816` | moving_source | cede r=2.5 mm · retouched · slewed | 85,870 | 2.046 | 1.939 |
| `sjfdon-64x3-ceded-20260806-151816` | moving_source | cede r=2.5 mm · slewed | 85,870 | 2.341 | 2.236 |
| `rsjfdon-64x3-ceded-circle-20260807-103901` | moving_source | cede r=2.5 mm, 원형 · retouched · slewed | 85,870 | 2.371 | 2.244 |
| `jfdon-64x3-ceded-20260805-195447` | moving_source | cede r=2.5 mm | 85,870 | 2.533 | 2.414 |
| `pkfdon-64x3-circle-20260806-145917` | none | patch r=2.5 mm, 원형 | 85,867 | 2.665 | 2.319 |
| `pkfdon-64x3-20260805-132619` | none | patch r=2.5 mm | 85,867 | 2.694 | 2.531 |
| `rjfdon-64x3-ceded-20260806-115845` | moving_source | cede r=2.5 mm · retouched | 85,870 | 2.777 | 2.633 |
| `rpkfdon-64x3-20260806-104123` | none | patch r=2.5 mm · retouched | 85,867 | 2.908 | 2.722 |
| `rpkfdon-64x3-circle-larger-20260806-165159` | none | patch r=3.25 mm, 원형 · retouched | 85,867 | 2.917 | 2.697 |
| `rpkfdon-64x3-circle-20260806-145922` | none | patch r=2.5 mm, 원형 · retouched | 85,867 | 2.919 | 2.526 |
| `rgfdon-64x3-ceded-20260806-115845` | gaussian | cede r=2.5 mm · retouched | 85,871 | 4.253 | 4.088 |
| `gfdon-64x3-ceded-20260805-155800` | gaussian | cede r=2.5 mm | 85,871 | 4.345 | 4.178 |
| `fdon-64x3-ceded-20260805-190654` | none | cede r=2.5 mm | 85,867 | 4.874 | 4.691 |
| `rfdon-64x3-ceded-20260806-104123` | none | cede r=2.5 mm · retouched | 85,867 | 5.014 | 4.823 |
| `gfdon-64x3-20260805-112604` | gaussian | 전체 평판 | 85,871 | 8.889 | 8.235 |
| `jfdon-64x3-20260805-120818` | moving_source | 전체 평판 | 85,870 | 9.850 | 9.208 |
| `fdon-64x3-20260805-105617` | none | 전체 평판 | 85,867 | 16.335 | 15.692 |

`iterations` 140,000은 기본값이 아니다 — `_pathdon.py`의 기본값은 40,000이고 `--hidden`,
`--latent-dim`도 기본값(128x4 / 128)과 다르게 지정됐다.

## R02 — Supervised MSE MLP, 64x3 · 18 runs

```
optimizer  adam        epochs      20 x 1,000 = 20,000
lr         1e-3        batch_size  8,192
hidden     (64, 64, 64)   activation  silu
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `cjmlp-64x3-175W-ceded-20260805-181635` | 175 W · 빔 창 제외 | 8,719 | 0.372 |
| `cgmlp-64x3-175W-ceded-20260805-181531` | 175 W · 빔 창 제외 | 8,717 | 0.488 |
| `cmlp-64x3-175W-ceded-20260805-181441` | 175 W · 빔 창 제외 | 8,715 | 0.759 |
| `cpkmlp-64x3-175W-ex1-beam-20260804-110157` | 175 W · exclude 1 · 빔 근방 r=2.5 mm | 8,715 | 1.006 |
| `cjmlp-64x3-175W-20260805-181324` | 175 W | 8,719 | 1.046 |
| `cpkmlp-64x3-175W-beam-20260805-181219` | 175 W · 빔 근방 r=2.5 mm | 8,715 | 1.096 |
| `cjmlp-64x3-175W-ex1-20260804-114236` | 175 W · exclude 1 | 8,719 | 1.204 |
| `cgmlp-64x3-175W-20260715-160327` | 175 W | 8,717 | 1.467 |
| `cmlp-64x3-175W-20260715-160227` | 175 W | 8,715 | 1.500 |
| `cgmlp-64x3-175W-ex1-20260731-151913` | 175 W · exclude 1 | 8,717 | 1.532 |
| `cmlp-64x3-175W-ex2-20260731-151826` | 175 W · exclude 2 | 8,715 | 1.550 |
| `cjmlp-64x3-175W-snap0.1-20260807-174737` | 175 W · 0.1 s 스냅샷 | 8,719 | 1.659 |
| `cmlp-64x3-175W-ex1-20260731-151739` | 175 W · exclude 1 | 8,715 | 1.689 |
| `cgmlp-64x3-175W-ex2-20260731-152008` | 175 W · exclude 2 | 8,717 | 1.771 |
| `cgmlp-64x3-175W-snap0.1-20260807-171452` | 175 W · 0.1 s 스냅샷 | 8,717 | 2.221 |
| `gmlp-64x3-20260713-154948` | 7개 파워 · P 입력 포함 | 8,783 | 2.396 |
| `mlp-64x3-20260713-113936` | 7개 파워 · P 입력 포함 | 8,781 | 2.568 |
| `cmlp-64x3-175W-snap0.1-20260807-171355` | 175 W · 0.1 s 스냅샷 | 8,715 | 2.814 |

## R03 — Supervised MSE MLP, 128x3 (시드 반복 세트) · 5 runs

```
optimizer  adam        epochs      20 x 1,000 = 20,000
lr         1e-3        batch_size  8,192
hidden     (128, 128, 128)   activation  silu
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `mlp-small-s1-20260713-150633` | 7개 파워 · 시드 반복 1 | 33,933 | 1.457 |
| `mlp-small-20260713-150632` | 7개 파워 · 시드 기준 (`s0`) | 33,933 | 1.675 |
| `gmlp-small-20260713-154943` | 7개 파워 · 가우시안 게이트 | 33,935 | 1.951 |
| `mlp-small-s2-20260713-150640` | 7개 파워 · 시드 반복 2 | 33,933 | 2.576 |
| `mlp-small-s3-20260713-150645` | 7개 파워 · 시드 반복 3 | 33,933 | 5.643 |

체크포인트 `mlp-small-20260713-150632.pt`의 런 디렉터리는 `mlp-small-s0-20260713-150632`다.

## R04 — PI-DeepONet (구버전), 128x4 / latent 128 · 5 runs

```
optimizer  adam        iterations      20,000        batch_data      4,096
lr         1e-3        latent_dim      128           batch_physics   2,048
hidden     (128, 128, 128, 128)                      batch_boundary  1,024
w_data / w_pde / w_bc / w_ic   1.0 / 1.0 / 1.0 / 1.0
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `gpidon_old-20260714-111339` | 가우시안 게이트 · `gate_offset_init` 0.5 | 133,007 | 11.678 |
| `pidon_old-s1-20260714-123130` | 시드 반복 1 | 133,006 | 12.804 |
| `pidon_old-s2-20260714-124223` | 시드 반복 2 | 133,006 | 13.796 |
| `pidon_old-s3-20260714-125325` | 시드 반복 3 | 133,006 | 15.393 |
| `pidon_old-20260714-113714` | 기준 | 133,006 | 16.924 |

손실 가중치가 네 항 모두 1.0인데, 지금 `train.py`의 기본값은 `1 / 1e-4 / 1e-4 / 1e-4`다.
재현하려면 명시적으로 지정해야 한다.

## R05 — DeepONet, 단일 시점 출력 (`*don`), 64x3 / latent 128 · 4 runs

```
optimizer  adam        iterations  140,000     latent_dim  128
lr         3e-4        batch       16,392      sensors     64
hidden     (64, 64, 64)                        holdout     175 W
```

| 체크포인트 | gate | 변형 | params | val RMSE | holdout |
|---|---|---|---:|---:|---:|
| `gdon-64x3-20260804-231046` | gaussian | — | 46,417 | 21.532 | 20.519 |
| `jdon-64x3-20260804-233928` | moving_source | — | 46,416 | 24.450 | 23.023 |
| `don-64x3-20260804-224218` | none | 게이트 없는 기준선 | 46,413 | 30.095 | 28.383 |
| `pkdon-64x3-20260805-000830` | none | 빔 근방 r=2.5 mm 패치 | 46,413 | 50.006 | 47.861 |

## R06 — PINN MLP, 256x4 / 40k iteration · 3 runs

```
optimizer  adam        iterations      40,000        batch_data      4,096
lr         1e-3        activation      silu          batch_physics   2,048
hidden     (256, 256, 256, 256)                      batch_boundary  1,024
w_data / w_pde / w_bc / w_ic   1.0 / 1e-4 / 1e-4 / 1e-4
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `cpimlp-256x4-175W-20260808-002605` | 175 W · P 입력 없음 | 198,925 | 0.294 |
| `cpimlp-256x4-175W-snap0.1-20260808-005010` | 175 W · 0.1 s 스냅샷 | 198,925 | 0.376 |
| `pimlp-20260731-125632` | 7개 파워 · P 입력 포함 | 199,182 | 0.460 |

## R07 — Supervised MSE MLP, 256x4 · 2 runs

```
optimizer  adam        epochs      20 x 1,000 = 20,000
lr         1e-3        batch_size  8,192
hidden     (256, 256, 256, 256)   activation  silu
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `gmlp-20260713-154938` | 7개 파워 · 가우시안 게이트 | 199,183 | 0.630 |
| `mlp-20260731-103317` | 7개 파워 · 게이트 없음 | 199,181 | 0.809 |

## R08 — 활성함수 절제, 64x3 sigmoid · 2 runs

```
activation sigmoid     epochs      20 x 1,000 = 20,000
optimizer  adam        batch_size  8,192
lr         1e-3        hidden      (64, 64, 64)
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `cgmlp-64x3-175W-sigmoid-20260716-153956` | 175 W · R02의 silu 대응짝 1.467 | 8,717 | 5.759 |
| `cmlp-64x3-175W-sigmoid-20260716-153901` | 175 W · R02의 silu 대응짝 1.500 | 8,715 | 13.633 |

## R09 — PINN MLP, 64x3 / 20k iteration · 2 runs

```
optimizer  adam        iterations      20,000        batch_data      4,096
lr         1e-3        activation      silu          batch_physics   2,048
hidden     (64, 64, 64)                              batch_boundary  1,024
w_data / w_pde / w_bc / w_ic   1.0 / 1e-4 / 1e-4 / 1e-4
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `cpimlp-64x3-175W-20260730-142236` | 175 W | 8,717 | 2.902 |
| `cpimlp-64x3-175W-snap0.1-20260807-184200` | 175 W · 0.1 s 스냅샷 | 8,717 | 3.357 |

## R10 — PI-DeepONet (구버전), 64x3 / latent 128 · 2 runs

```
optimizer  adam        iterations      20,000        batch_data      4,096
lr         1e-3        latent_dim      128           batch_physics   2,048
hidden     (64, 64, 64)                              batch_boundary  1,024
w_data / w_pde / w_bc / w_ic   1.0 / 1.0 / 1.0 / 1.0
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `gpidon_old-64x3-20260714-132103` | 가우시안 게이트 | 33,743 | 21.888 |
| `pidon_old-64x3-20260714-131121` | 게이트 없음 | 33,742 | 24.481 |

## R11 — 스펙트럴 MLP (`fmlp`), 배치 없는 전체 코퍼스 학습 · 2 runs

```
optimizer  adam        epochs      20,000        kx / ky        19 / 5
lr         1e-3        batch       없음 — 56행 전체    energy_target  0.9999
hidden     (128, 128, 128)                       norm           global
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `fmlp-20260714-135906` | de-rotation 적용 (`derotate=1`) | 1,542,758 | 0.353 |
| `fmlp-ablation-20260714-140131` | `--no-derotate` (`derotate=0`) | 1,542,758 | 0.421 |

## R12 — L-BFGS 웜스타트, 64x3 고정 배치 · 2 runs

```
optimizer  lbfgs       epochs        20 x 25 = 500     history   100
lr         1.0         lbfgs_batch   65,536 (고정)      max_iter  20
hidden     (64, 64, 64)                                스케줄     없음
```

| 체크포인트 | 데이터 / 변형 | params | val RMSE |
|---|---|---:|---:|
| `cgmlp-64x3-175W-lbfgs-warm-20260715-163420` | 175 W · Adam 체크포인트에서 `--init-from` | 8,717 | 1.489 |
| `cmlp-64x3-175W-lbfgs-warm-20260715-163358` | 175 W · Adam 체크포인트에서 `--init-from` | 8,715 | 1.500 |

## R13–R22 — 단독 레시피 · 10 runs

같은 설정을 공유하는 짝이 없는 런.

| 체크포인트 | opt | lr | 스텝 | batch | hidden | 이 런만의 설정 | val RMSE |
|---|---|---:|---:|---:|---|---|---:|
| `pimlp-small-20260729-161739` | adam | 1e-3 | 40,000 | 4096/2048/1024 | 128x3 | PINN 가중치 1 / 1e-4 x3 | 0.821 |
| `mlp-small-20260710-142936` | adam | 1e-3 | 20 x 1,000 | 8,192 | 209x4 | 폭·깊이 스윕의 한 점 (64x3 → 128x3 → 209x4 → 256x4) | 0.829 |
| `pimlp-64x3-20260729-164512` | adam | 1e-3 | 40,000 | 4096/2048/1024 | 64x3 | PINN 가중치 1 / 1e-4 x3 | 0.896 |
| `gdon_old-20260714-110415` | adam | 1e-3 | 20,000 | 4,096 | 128x4 | latent 128 · `gate_offset_init` 0.5 · 물리 손실 없음 | 2.950 |
| `cpimlp-64x3-175W-lbfgs-warm-20260730-155147` | lbfgs | 1.0 | 500 | 4096/2048/1024 | 64x3 | PINN 점집합을 한 번 뽑아 고정 · `--init-from` | 4.113 |
| `gdon_old-64x3-20260714-131006` | adam | 1e-3 | 20,000 | 4,096 | 64x3 | latent 128 · 물리 손실 없음 | 6.270 |
| `mlp-full-lbfgs-75-20260715-123419` | lbfgs | 1.0 | 15 x 5 | 8,317,260 | 256x4 | 코퍼스 전체가 한 배치 · 75 스텝 | 9.811 |
| `cpimlp-64x3-175W-sigmoid-20260730-143049` | adam | 1e-3 | 20,000 | 4096/2048/1024 | 64x3 | activation sigmoid · R09의 silu 대응짝 2.902 | 14.012 |
| `mlp-full-lbfgs-20260715-113749` | lbfgs | 1.0 | 5 x 4 | 8,317,260 | 256x4 | 코퍼스 전체가 한 배치 · 20 스텝 | 19.919 |
| `don-256x6-20260805-102248` | adam | 3e-4 | — | — | 256x6 | latent 256 · **hparams 미기록**, 체크포인트에서만 복원 | 36.942 |

---

# 알아둘 것

- **`don-256x6`은 하이퍼파라미터 기록이 없다.** 해당 런의 `add_hparams`가 실행되지 않았다.
  표의 `hidden` · `latent_dim`은 체크포인트의 `architecture`에서, lr은 `_pathdon`의 기본값
  3e-4에서 온 추정이다. iteration 수는 복원할 수 없다.

- **구버전 PI-DeepONet의 손실 가중치는 현재 기본값과 다르다.** `pidon_old` · `gpidon_old` 런은
  네 항 모두 1.0이지만, 지금 `train.py`의 기본값은 `1 / 1e-4 / 1e-4 / 1e-4`다.

- **DeepONet 계열의 `iterations` 140,000은 기본값이 아니다.** `_pathdon.py`의 기본값은
  40,000이고, `--hidden` · `--latent-dim`도 기본값(128x4 / 128)과 다르게 지정됐다.

- **시드 반복 런의 실제 시드 값은 기록되지 않았다.** `--seed`는 `add_hparams`에 포함되지 않는다.
  `-s1/-s2/-s3`가 서로 다른 시드라는 것만 태그로 확인된다.

- **`legacy/checkpoints/`의 두 파일은 집계에서 제외했다.** 대응하는 런 디렉터리가 없어
  하이퍼파라미터를 복원할 수 없다 — `mlp-baseline-20260710-114222` (256x4, 199,181p, val 2.367)
  과 `mlp-shrunk-20260710-123834` (256x4, 199,181p, val 1.071).

- **`runs/`에는 86개가 있고 그중 체크포인트가 남지 않은 런이 있다.** 예: `cjmlp-64x3-175W-ex1-20260804-113403`.
  집계는 체크포인트 쪽을 기준으로 삼았다.

- **`pidon_old` · `gpidon_old` 체크포인트는 그냥은 `torch.load`가 실패한다.** `models.pidon` →
  `models.pidon_old` 모듈 리네임 이전에 저장돼서, 피클이 옛 경로를 참조한다. 읽으려면
  `sys.modules`에 shim을 등록해야 한다.
