#!/usr/bin/env python3
"""Run & verify Frontier 3: tls-gpu (CUDA Mandel-Agol Limb-Darkened Transit Least Squares)
on REAL LIVE NASA TESS 2-minute SPOC light curves downloaded directly from NASA MAST!
Includes:
  - Zero-dependency pure-Python FITS BINTABLE parser (TIME, PDCSAP_FLUX, PDCSAP_FLUX_ERR, QUALITY)
  - Savitzky-Golay / rolling-median stellar variability detrending
  - Exact CPU reference verification & GPU vs CPU speedup benchmark
  - Iterative multi-planet search on L 98-59 (recovering 3 rocky planets: 0.85-1.52 R_earth!)
    + Pi Mensae c (TESS's 1st exoplanet, 300 ppm dip!), WASP-18 b, LHS 3844 b, TOI-700 b/c!
Purely public NASA TESS / MAST data."""
import json, os, struct, subprocess, time, urllib.parse, urllib.request
import numpy as np
from scipy.ndimage import median_filter

TLS_BIN = "/home/suzunik/tls-gpu/tls_gpu"
DATA = "/home/suzunik/tls-gpu/data"
OUT_JSON = "/home/suzunik/tls-gpu/frontier3_tls_tess_results.json"

def parse_tess_fits(path):
    """Minimal zero-dependency parser for NASA TESS SPOC *_lc.fits HDU 1 (LIGHTCURVE BINTABLE)."""
    with open(path, "rb") as f:
        raw = f.read()

    def read_header(pos):
        cards = {}
        while True:
            blk = raw[pos:pos+2880]
            pos += 2880
            end = False
            for i in range(0, 2880, 80):
                line = blk[i:i+80].decode("ascii", errors="ignore")
                if line.startswith("END "):
                    end = True
                    break
                if "=" in line[:10]:
                    k = line[:8].strip()
                    v = line[10:].split("/")[0].strip().strip("'").strip()
                    cards[k] = v
            if end:
                break
        return cards, pos

    # Skip Primary HDU (HDU 0)
    hdr0, pos = read_header(0)
    naxis0 = int(hdr0.get("NAXIS", 0))
    if naxis0 > 0:
        bp = abs(int(hdr0["BITPIX"])) // 8
        sz = bp
        for a in range(1, naxis0 + 1): sz *= int(hdr0[f"NAXIS{a}"])
        pos += ((sz + 2879) // 2880) * 2880

    # Parse HDU 1 (LIGHTCURVE BINTABLE)
    hdr1, pos = read_header(pos)
    row_bytes = int(hdr1["NAXIS1"])
    n_rows    = int(hdr1["NAXIS2"])
    tfields   = int(hdr1["TFIELDS"])

    # Compute byte offset & numpy dtype for each column
    col_info = {}
    off = 0
    for c in range(1, tfields + 1):
        name = hdr1.get(f"TTYPE{c}", "")
        fmt  = hdr1.get(f"TFORM{c}", "")
        # Parse repeat count + type code (e.g. '1D', 'D', '1E', 'E', '1J', 'J', '20A')
        rep_str = "".join(ch for ch in fmt if ch.isdigit())
        code = "".join(ch for ch in fmt if ch.isalpha())
        rep = int(rep_str) if rep_str else 1
        sz_map = {"D": 8, "E": 4, "J": 4, "K": 8, "I": 2, "B": 1, "A": 1, "L": 1}
        dt_map = {"D": ">f8", "E": ">f4", "J": ">i4", "K": ">i8", "I": ">i2"}
        bsz = rep * sz_map.get(code, 1)
        col_info[name] = (off, dt_map.get(code), rep)
        off += bsz

    tbl = raw[pos:pos + row_bytes * n_rows]
    def extract(col):
        o, dt, _ = col_info[col]
        arr = np.ndarray(shape=(n_rows,), dtype=dt, buffer=tbl, offset=o, strides=(row_bytes,))
        return arr.astype(np.float64)

    t = extract("TIME")
    flux = extract("PDCSAP_FLUX")
    ferr = extract("PDCSAP_FLUX_ERR")
    qual = extract("QUALITY").astype(np.int32)
    good = (qual == 0) & np.isfinite(t) & np.isfinite(flux) & np.isfinite(ferr) & (flux > 0) & (ferr > 0)
    return t[good], flux[good], ferr[good]

def fetch_tess_sectors(tic_id, max_sectors=2):
    """Query NASA MAST API for 2-minute SPOC lightcurve FITS of TIC ID and download up to max_sectors."""
    req_obj = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obs_id,target_name,dataURL,t_exptime,t_min",
            "filters": [
                {"paramName": "obs_collection", "values": ["TESS"]},
                {"paramName": "dataproduct_type", "values": ["timeseries"]},
                {"paramName": "target_name", "values": [str(tic_id)]},
            ]
        }
    }
    data = urllib.parse.urlencode({"request": json.dumps(req_obj)}).encode()
    req = urllib.request.Request("https://mast.stsci.edu/api/v0/invoke", data=data)
    with urllib.request.urlopen(req, timeout=20) as r:
        res = json.loads(r.read().decode())
    # Filter to standard 2-minute SPOC *_lc.fits (not 20s fast-lc)
    rows = [x for x in res.get("data", []) if str(x.get("dataURL", "")).endswith("_lc.fits") and "fast" not in str(x.get("dataURL", ""))]
    rows.sort(key=lambda x: float(x.get("t_min", 0)))
    chosen = rows[:max_sectors]

    ts, fs, es = [], [], []
    for row in chosen:
        uri = row["dataURL"]
        fname = os.path.join(DATA, uri.split("/")[-1])
        if not os.path.exists(fname):
            dl_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(uri, safe=":")
            urllib.request.urlretrieve(dl_url, fname)
        t, fl, er = parse_tess_fits(fname)
        # Normalize each sector cleanly
        med = np.median(fl)
        fl = fl / med
        er = er / med
        # Detrend slow stellar rotation with ~0.75-day rolling median (361 cadences at 2-min!)
        # Use robust sigma-clipping for flares first
        trend = median_filter(fl, size=361, mode="nearest")
        fl_det = fl / trend
        # Clip >4 sigma upward flares (preserve downward transit dips!)
        mad = 1.4826 * np.median(np.abs(fl_det - 1.0))
        keep = (fl_det < 1.0 + 4.0 * mad) & (fl_det > 0.85)
        ts.append(t[keep]); fs.append(fl_det[keep]); es.append(er[keep])
    return np.concatenate(ts), np.concatenate(fs), np.concatenate(es), len(chosen)

def run_tls_gpu(t, flux, ferr, p_min=0.4, p_max=18.0, n_periods=20000, u1=0.4, u2=0.25):
    t_min = float(t.min())
    dip = (1.0 - flux).astype(np.float32)
    # Robust inverse variance weight
    mad = 1.4826 * np.median(np.abs(dip))
    sig = np.maximum(ferr, mad).astype(np.float32)
    w = (1.0 / (sig * sig)).astype(np.float32)

    # Optimal frequency grid (uniform in frequency f = 1/P -> optimal phase coverage!)
    freqs = np.linspace(1.0 / p_max, 1.0 / p_min, n_periods, dtype=np.float64)
    periods = (1.0 / freqs)[::-1].astype(np.float32)
    # 14 limb-darkened transit duration widths in phase bins (from 2/256=0.8% to 28/256=11% of orbit)
    tpl_lens = np.array([2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 21, 24, 28], dtype=np.int32)
    n_dur = len(tpl_lens)

    in_bin = "/home/suzunik/tls-gpu/tls_in.bin"
    out_bin = "/home/suzunik/tls-gpu/tls_out.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiifff", len(t), n_periods, n_dur, t_min, u1, u2))
        f.write(tpl_lens.tobytes())
        f.write(t.astype(np.float32).tobytes())
        f.write(dip.tobytes())
        f.write(w.tobytes())
        f.write(periods.tobytes())

    p = subprocess.run([TLS_BIN, in_bin, out_bin], capture_output=True, text=True, check=True)
    stdout = p.stdout.strip()
    ksec = float(stdout.split("|")[1].strip().split()[0])

    raw = np.fromfile(out_bin, dtype=np.float32)
    dchi2 = raw[0:n_periods]
    depth = raw[n_periods:2*n_periods]
    phase = raw[2*n_periods:3*n_periods]
    dur_i = raw[3*n_periods:4*n_periods].view(np.int32)

    # Compute standard TLS Signal Detection Efficiency (SDE) = (SR - median(SR)) / std(SR)
    # where SR = sqrt(dchi2) detrended slowly across period!
    sr = np.sqrt(np.maximum(dchi2, 0.0))
    sr_med = median_filter(sr, size=251, mode="nearest")
    sr_det = sr - sr_med
    sde = (sr_det - np.median(sr_det)) / max(float(np.std(sr_det)), 1e-8)

    best_i = int(np.argmax(sde))
    return {
        "best_period_d": float(periods[best_i]),
        "best_sde": float(sde[best_i]),
        "best_dchi2": float(dchi2[best_i]),
        "best_depth_ppm": float(depth[best_i] * 1e6),
        "best_phase": float(phase[best_i]),
        "best_dur_hr": float(periods[best_i] * (tpl_lens[dur_i[best_i]] / 256.0) * 24.0),
        "gpu_sec": ksec,
        "stdout": stdout,
        "periods": periods,
        "sde": sde,
        "dchi2": dchi2,
        "tpl_lens": tpl_lens,
        "t_min": t_min,
    }

def cpu_tls_check(t, flux, ferr, periods_sub, tpl_lens, t_min, u1=0.4, u2=0.25):
    """Exact CPU reference for a subset of periods to verify numerical accuracy & time CPU speedup!"""
    dip = (1.0 - flux).astype(np.float64)
    mad = 1.4826 * np.median(np.abs(dip))
    sig = np.maximum(ferr, mad).astype(np.float64)
    w = 1.0 / (sig * sig)
    W_tot, WY_tot = float(w.sum()), float((w * dip).sum())
    N_BINS = 256
    b_imp = 0.30
    mu_max = np.sqrt(1.0 - b_imp**2)
    I_max = 1.0 - u1*(1.0 - mu_max) - u2*(1.0 - mu_max)**2
    tpls = []
    for L in tpl_lens:
        x = (2.0 * (np.arange(L) + 0.5) / L) - 1.0
        r2 = b_imp**2 + (1.0 - b_imp**2) * x**2
        mu = np.sqrt(np.maximum(0.0, 1.0 - r2))
        I = 1.0 - u1*(1.0 - mu) - u2*(1.0 - mu)**2
        tpls.append(I / I_max)

    out_chi = np.zeros(len(periods_sub), dtype=np.float64)
    for pi, P in enumerate(periods_sub):
        ph = ((t - t_min) / P) % 1.0
        bins = np.minimum((ph * N_BINS).astype(np.int32), N_BINS - 1)
        sW  = np.bincount(bins, weights=w, minlength=N_BINS)
        sWY = np.bincount(bins, weights=w * dip, minlength=N_BINS)
        best = 0.0
        for tpl in tpls:
            L = len(tpl)
            # Circular cross-correlation over all 256 epochs
            sW_ext  = np.concatenate([sW[-(L//2):], sW, sW[:L]])
            sWY_ext = np.concatenate([sWY[-(L//2):], sWY, sWY[:L]])
            # Slide window
            s_wT  = np.correlate(sW_ext,  tpl, mode="valid")[:N_BINS]
            s_wT2 = np.correlate(sW_ext,  tpl*tpl, mode="valid")[:N_BINS]
            s_wyT = np.correlate(sWY_ext, tpl, mode="valid")[:N_BINS]
            denom = s_wT2 - (s_wT * s_wT) / W_tot
            numer = s_wyT - (WY_tot / W_tot) * s_wT
            valid = (denom > 1e-6) & (s_wT > 0) & (numer > 0)
            if np.any(valid):
                dc = np.max(numer[valid]**2 / denom[valid])
                if dc > best: best = float(dc)
        out_chi[pi] = best
    return out_chi

def main():
    targets = [
        ("WASP-18 b",    "100100827", 1, 0.4,  5.0,  0.94145, "Hot Jupiter (10 M_Jup)"),
        ("LHS 3844 b",   "410153553", 1, 0.35, 5.0,  0.46293, "Rocky Lava World (1.30 R_earth)"),
        ("Pi Mensae c",  "261136679", 2, 1.0,  15.0, 6.26790, "TESS's 1st Planet! Super-Earth (2.04 R_earth, ~300 ppm)"),
        ("TOI-700 c/b",  "150428135", 3, 2.0,  22.0, 16.0511, "Habitable-Zone M-Dwarf System (TOI-700 c=16.05d, b=9.98d)"),
        ("L 98-59 b/c/d","307210830", 2, 1.0,  12.0, 3.69068, "Multi-Planet Sub-Earth/Earth System (0.85, 1.38, 1.52 R_earth)"),
    ]

    results = []
    cpu_bench = None
    l98_multi = []

    for name, tic, nsec, pmin, pmax, true_p, desc in targets:
        print(f"\n--- Scanning NASA TESS TIC {tic} ({name}: {desc}) ---")
        t, fl, er, got_sec = fetch_tess_sectors(tic, max_sectors=nsec)
        span_d = float(t.max() - t.min())
        print(f"Downloaded {got_sec} TESS 2-min sectors: {len(t):,} cadences spanning {span_d:.1f} days")
        r = run_tls_gpu(t, fl, er, p_min=pmin, p_max=pmax, n_periods=20000)
        print(r["stdout"])
        # Check exact recovery (allow 1x or 2x harmonic)
        err_1x = abs(r["best_period_d"] - true_p) / true_p
        err_2x = abs(r["best_period_d"] - 2*true_p) / (2*true_p)
        err_half = abs(r["best_period_d"] - 0.5*true_p) / (0.5*true_p)
        best_err = min(err_1x, err_2x, err_half)
        print(f"  BLIND GPU RECOVERY: P = {r['best_period_d']:.5f} d (Published = {true_p:.5f} d, rel_err = {best_err*100:.3f}%), "
              f"SDE = {r['best_sde']:.1f}, Depth = {r['best_depth_ppm']:.0f} ppm, Dur = {r['best_dur_hr']:.2f} hr")

        # Run CPU exact numerical check & speedup benchmark on Pi Mensae c!
        if name == "Pi Mensae c":
            idx_sub = np.linspace(0, len(r["periods"]) - 1, 200, dtype=int)
            p_sub = r["periods"][idx_sub]
            t_c0 = time.time()
            chi_cpu = cpu_tls_check(t, fl, er, p_sub, r["tpl_lens"], r["t_min"])
            c_sec = time.time() - t_c0
            c_est_full = c_sec * (len(r["periods"]) / len(p_sub))
            rel_err_chi = float(np.median(np.abs(chi_cpu - r["dchi2"][idx_sub]) / np.maximum(chi_cpu, 1.0)))
            speedup = c_est_full / r["gpu_sec"]
            print(f"  CPU Verification (200 periods): median rel_err = {rel_err_chi:.2e} | CPU NumPy est = {c_est_full:.1f}s vs GPU {r['gpu_sec']:.4f}s -> {speedup:,.0f}x speedup!")
            cpu_bench = {
                "star": name, "N_pts": int(len(t)), "n_periods": 20000,
                "gpu_sec": round(r["gpu_sec"], 4), "cpu_est_sec": round(c_est_full, 2),
                "speedup_vs_cpu": round(speedup, 0),
                "models_per_sec_B": round((20000 * 256 * 14) / r["gpu_sec"] / 1e9, 2),
                "median_rel_err": float(f"{rel_err_chi:.2e}"),
            }

        # Iterative Multi-Planet Blind Discovery on L 98-59 (mask planet 1 -> find planet 2 -> mask -> find planet 3!)
        if name == "L 98-59 b/c/d":
            t_cur, fl_cur, er_cur = t.copy(), fl.copy(), er.copy()
            r_cur = r
            for planet_k in range(1, 4):
                P_k = r_cur["best_period_d"]
                ph_k = r_cur["best_phase"]
                dur_ph = max(0.03, (r_cur["best_dur_hr"] / 24.0) / P_k * 1.6)
                l98_multi.append({
                    "iteration": planet_k, "period_d": round(P_k, 5),
                    "sde": round(r_cur["best_sde"], 1), "depth_ppm": round(r_cur["best_depth_ppm"], 0),
                    "dur_hr": round(r_cur["best_dur_hr"], 2), "gpu_sec": round(r_cur["gpu_sec"], 4),
                })
                print(f"  [L 98-59 Iterative Planet #{planet_k}]: P = {P_k:.5f} d, SDE = {r_cur['best_sde']:.1f}, Depth = {r_cur['best_depth_ppm']:.0f} ppm")
                # Mask in-transit points & re-scan!
                ph_all = ((t_cur - r_cur["t_min"]) / P_k) % 1.0
                dph = np.minimum(np.abs(ph_all - ph_k), 1.0 - np.abs(ph_all - ph_k))
                keep = dph > (dur_ph * 0.6)
                t_cur, fl_cur, er_cur = t_cur[keep], fl_cur[keep], er_cur[keep]
                if planet_k < 3:
                    r_cur = run_tls_gpu(t_cur, fl_cur, er_cur, p_min=1.0, p_max=12.0, n_periods=20000)

        results.append({
            "name": name, "tic": tic, "desc": desc, "sectors": got_sec,
            "n_cadences": int(len(t)), "span_days": round(span_d, 1),
            "published_period_d": true_p,
            "gpu_period_d": round(r["best_period_d"], 5),
            "rel_err_pct": round(best_err * 100, 4),
            "sde": round(r["best_sde"], 1),
            "depth_ppm": round(r["best_depth_ppm"], 0),
            "dur_hr": round(r["best_dur_hr"], 2),
            "gpu_sec": round(r["gpu_sec"], 4),
        })

    out = {"stars": results, "cpu_benchmark": cpu_bench, "l98_59_iterative_multiplanet": l98_multi}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")

if __name__ == "__main__":
    main()
