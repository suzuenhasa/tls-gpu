> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# tls-gpu

**Zero-dependency CUDA C++17 Mandel–Agol Quadratic Limb-Darkened Transit Least Squares (`TLS`) Exoplanet Detection Engine for NASA TESS & Kepler Light Curves.**

Inspired by Hippke & Heller (2019), *Astronomy & Astrophysics* 623, A39 (`transitleastsquares`).

## Why This Exists

Transit Least Squares (`TLS`) outperforms Box Least Squares (`BLS`) for small Earth- and super-Earth-sized planets by modeling smooth limb-darkened planetary ingress/egress curves, but searching tens of thousands of trial periods × phases × transit durations is heavily CPU-bound.

`tls-gpu` maps each trial orbital period to one CUDA thread block (`256` threads):
1. Phase-folds all light-curve cadences into `256` shared-memory weighted phase bins (`sm_W`, `sm_WY`).
2. Evaluates **14 quadratic limb-darkened Mandel–Agol chord templates** (`u1 = 0.4, u2 = 0.25`) across all `256` orbital phases in parallel using analytic profile-likelihood $\Delta\chi^2$ with free out-of-transit baseline.
3. Block-reduces the optimal transit depth, duration, and phase per period, yielding **71.7 Million transit models per star in `17–50 ms`** on an RTX 2070 (**peak `4.30 BILLION` TLS models/s**, **`930×` faster than CPU NumPy**).

## Real Live NASA TESS 2-Minute SPOC Light-Curve Benchmark

Downloaded directly from NASA MAST (`PDCSAP_FLUX`, zero external astronomy dependencies):

| Star / Planet | Published Period | Blind `tls-gpu` Period | Relative Error | SDE | Depth (ppm) | `tls-gpu` Time (71.7M models) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **WASP-18 b** *(Hot Jupiter)* | `0.94145 d` | **`0.94144 d`** | **`0.001%`** | `10.5` | `10,546` | **`0.0170 s`** (`4.22B/s`) |
| **LHS 3844 b** *(1.30 R⊕ Lava World)* | `0.46293 d` | **`0.46296 d`** | **`0.007%`** | `15.4` | `4,484` | **`0.0167 s`** (`4.30B/s`) |
| **TOI-700 c** *(M-Dwarf HZ System)* | `16.0511 d` | **`8.02601 d`** *(P/2)* | **`0.006%`** | `8.2` | `1,003` | **`0.0983 s`** |
| **L 98-59 c** *(1.38 R⊕, Iter #1)* | `3.69068 d` | **`3.69087 d`** | **`0.005%`** | `20.5` | `1,502` | **`0.0497 s`** |
| **L 98-59 b** *(**0.85 R⊕ Sub-Earth!**, Iter #2)* | `2.25311 d` | **`2.25311 d`** | **`0.000%`** | `13.1` | `587` | **`0.049 s`** |
| **L 98-59 d** *(1.52 R⊕, Iter #3)* | `7.45072 d` | **`7.44842 d`** | **`0.031%`** | `15.2` | `890` | **`0.049 s`** |

*Iterative multi-planet masking on `L 98-59` blindly recovered **all three rocky worlds** (down to sub-Earth `0.85 R⊕`, `587 ppm` dip) in `< 0.15 s` total GPU time.*

## Build & Run
```bash
make ARCH=sm_75
python3 run_tls_tess.py
```

## License
MIT License — aligned with `hippke/tls`.
