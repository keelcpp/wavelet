# stem::wavelet

Zero-STL C++20 discrete, stationary, and continuous wavelet transform library built on [`keel`](https://github.com/keelcpp/keel) and [`keel::fft`](https://github.com/keelcpp/fft).

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **55 built-in filter banks**: `haar`, `db1..db10`, `sym2..sym10`, `coif1..coif5`, `bior1.1..bior6.8`, `rbio1.1..rbio6.8`, plus `orthfilt` and in-place-safe `qmf`
- **1D & 2D DWT**: `dwt`, `idwt`, `dwt2`, `idwt2` with periodic half-point symmetric boundary extension (handles arbitrary signal lengths including `n < lf` and single-branch `idwt`)
- **Multilevel 1D & 2D DWT**: `wavedec`, `waverec`, `appcoef`, `detcoef`, `wrcoef`, `upcoef`, overflow-safe `wenergy`, exact integer `wmaxlev`, `wavedec2`, `waverec2`, `appcoef2`, `detcoef2`
- **Haar & dyadic primitives**: `haar_step`/`ihaar_step` (orthogonal & integer lifting, real & complex), `dyaddown_1d`/in-place-safe `dyadup_1d`
- **Undecimated transforms**: O(`N * lf`) à trous `swt_ad`, overflow-free `modwt` / `imodwt`
- **Continuous wavelets & CWT**: `mexihat`, `morlet`, `meyeraux`, `shanwavf`, `cmorwavf`, `fbspwavf`, `gauswavf`, `cgauwavf`, `wavefun_psi`, `centfrq`, and analytic 1D `cwt` (Morse, Analytic Morlet, Bump)
- **Denoising & entropy**: NaN-propagating `threshold_soft`, `threshold_hard`, `noise_sigma_mad`, `denoise_visushrink`, `entropy` (Shannon, LogEnergy, Threshold, SURE, Norm)
- **Boundary extension**: `wextend_1d` supporting all 9 modes (`sym`, `symw`, `asym`, `asymw`, `sp0`, `sp1`, `per`, `zpd`, `ppd`) for arbitrary extension lengths `lf >= 0`
- Zero STL headers in public headers and implementation; full `-fno-exceptions -fno-rtti` support

## Usage

```cpp
#include <stem/wavelet.h>

auto fb = stem::wavelet::lookup_filters("db4").value();
keel::f64 x[16] = {1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0,
                   -1.0, -2.0, -3.0, -4.0, -3.0, -2.0, -1.0, 0.0};
auto dec = stem::wavelet::wavedec(x, 2, fb).value();
auto rec = stem::wavelet::waverec(dec.c, dec.l, fb).value();
```

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 tests/verify_reference.py ./build/test_wavelet
```

`-fno-exceptions -fno-rtti` build:

```bash
cmake -S . -B build-noeh -DCMAKE_BUILD_TYPE=Release -DSTEM_WAVELET_NO_EXCEPTIONS_RTTI=ON
cmake --build build-noeh -j
ctest --test-dir build-noeh --output-on-failure
```
