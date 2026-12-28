#!/usr/bin/env python3
"""End-to-end validation: GLASS and Uchuu mocks with LSDR10 systematic contamination.

Phases
------
1. Load Uchuu lightcone mock and measure n(z).
2. Generate a GLASS full-sky mock matched to the Uchuu n(z) and surface density.
3. Load LSDR10 systematic maps.
4. For each mock source (GLASS, Uchuu) and each of 9 contamination configurations
   (3 levels × 3 scenarios):
   a. Inject systematics → per-galaxy WEIGHT_CONT.
   b. Save contaminated catalog to FITS.
   c. Run decontamination methods (OLS, ISD-1, ElasticNet) and compute w(θ).
5. Save results summary to JSON.
6. Plot w(θ) recovery curves.

The GLASS universe is a parametric field of amplitude ``--cl-amplitude``.  The
ISD stopping rule is calibrated per mock source on uncontaminated GLASS
realisations: at ``--cl-amplitude`` by default, or from a matched spectrum
(``--isd-null-cl-file`` for GLASS, ``--uchuu-null-cl-file`` for Uchuu).

Usage
-----
python scripts/run_simulation_tests.py \\
    [--nside 64] \\
    [--n-glass 500000] \\
    [--methods OLS ISD-1 ElasticNet] \\
    [--output-dir data/simulations] \\
    [--syst-dir ~/data/legacysurvey/dr10/systematics/] \\
    [--uchuu-data ~/data/Uchuu/FullSky/mock_catalogues/.../..._DATA.fits.gz] \\
    [--uchuu-only | --glass-only] \\
    [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Default paths
_DEFAULT_UCHUU_BASE = os.path.expanduser(
    "~/data/Uchuu/FullSky/mock_catalogues/"
    "MOCK_VLIM_ANY_10.65_Mstar_12.0_0.05_z_0.26_N_0923373/"
    "MOCK_VLIM_ANY_10.65_Mstar_12.0_0.05_z_0.26_N_0923373"
)
_DEFAULT_SYST_DIR = os.path.expanduser("~/data/legacysurvey/dr10/systematics/")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nside", type=int, default=64, help="HEALPix NSIDE for maps (default 64)")
    p.add_argument("--n-glass", type=int, default=500_000, help="Target galaxy count for GLASS mock")
    p.add_argument("--methods", nargs="+", default=["OLS", "ISD-1", "ElasticNet"],
                   choices=["OLS", "ISD-1", "ISD-2", "ISD-3", "ISD-4", "ISD-5",
                            "ElasticNet", "MCMC-add", "MCMC-comb"],
                   help="ISD-<d> runs the marginal fit at polynomial degree d.  "
                        "1 is the DES Y1/Y3 choice, 3 the Y6 one; the rest are "
                        "there so the degree can be swept.")
    p.add_argument("--output-dir", default="data/simulations", help="Output directory")
    p.add_argument("--syst-dir", default=_DEFAULT_SYST_DIR)
    p.add_argument("--uchuu-data", default=_DEFAULT_UCHUU_BASE + "_DATA.fits.gz",
                   help="Uchuu galaxy catalogue; the randoms are the same name with _RAND.")
    p.add_argument("--uchuu-only", action="store_true", help="Skip GLASS mock generation")
    p.add_argument("--glass-only", action="store_true",
                   help="Skip Uchuu.  Without it a missing Uchuu catalogue is an error.")
    p.add_argument("--cl-amplitude", type=float, default=5e-4,
                   help="Amplitude of the parametric GLASS spectrum, for the universe and "
                        "for the ISD null unless a matched spectrum is given.")
    p.add_argument("--min-sep", type=float, default=0.1, help="Min angular separation (degrees)")
    p.add_argument("--max-sep", type=float, default=10.0, help="Max angular separation (degrees)")
    p.add_argument("--nbins", type=int, default=10, help="Number of angular bins")
    p.add_argument("--seed", type=int, default=0, help="Master random seed")
    p.add_argument("--isd-n-mocks", type=int, default=30,
                   help="GLASS null realisations for the ISD Delta chi^2_68 calibration "
                        "(per mock source; 0 disables and leaves the threshold uncalibrated)")
    p.add_argument("--responses", action="store_true",
                   help="Inject the non-linear response grid instead of the linear "
                        "3x3 grid.  The linear grid cannot separate ISD-1 from ISD-3, "
                        "because a linear marginal fit already suffices for a "
                        "contamination that is linear in every template.")
    p.add_argument("--response-kinds", nargs="+", default=None,
                   help="Subset of response kinds to inject (default: all six).")
    p.add_argument("--n-contaminated", type=int, default=None,
                   help="Contaminate only this many templates.  Below n_sys it "
                        "creates the true negatives that make greedy template "
                        "selection measurable; the default contaminates all.")
    p.add_argument("--isd-kwargs", type=str, default=None,
                   help='JSON dict of extra ISD arguments, e.g. \'{"isd_n_bins": 20}\'.')
    p.add_argument("--isd-null-cl-file", type=str, default=None,
                   help="Matched C_l (a *_match.json) for the ISD calibration null of the "
                        "GLASS source.  Without it the null is the parametric power law at "
                        "--cl-amplitude, the spectrum the GLASS universe is drawn from.")
    p.add_argument("--uchuu-null-cl-file", type=str, default=None,
                   help="Matched C_l (a *_match.json) for the ISD calibration null of the "
                        "Uchuu source.  Without it that null is the parametric power law "
                        "at --cl-amplitude.")
    p.add_argument("--nuts-warmup", type=int, default=1000,
                   help="NUTS window-adaptation steps (MCMC-comb).")
    p.add_argument("--nuts-samples", type=int, default=1000,
                   help="NUTS draws per chain (MCMC-comb).")
    p.add_argument("--dry-run", action="store_true", help="Validate setup only, no computation")
    return p.parse_args()


def _print_step(step: int, msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  Step {step}: {msg}")
    print(f"{'='*60}")


def _save_results(results: list[dict], output_dir: Path) -> None:
    """Serialise w(θ) results to JSON (numpy arrays → lists)."""
    def _convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    serializable = []
    for r in results:
        entry = {}
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                entry[k] = v.tolist()
            elif hasattr(v, "level"):  # ContaminationConfig
                entry[k] = {
                    "level": v.level,
                    "scenario": v.scenario,
                    "a_true": v.a_true.tolist(),
                    "b_true": v.b_true.tolist(),
                    "shape": v.shape,
                    # The true positives a selection rule has to find.  Without
                    # them precision and recall are not defined.
                    "contaminated": list(v.contaminated),
                    "responses": [
                        None if r is None else
                        {"kind": r.kind, "shape": r.shape, "amplitude": r.amplitude}
                        for r in v.responses
                    ],
                }
            elif isinstance(v, dict):
                entry[k] = {kk: _convert(vv) for kk, vv in v.items()}
            else:
                entry[k] = _convert(v)
        serializable.append(entry)

    out_path = output_dir / "results_summary.json"
    out_path.write_text(json.dumps(serializable, indent=2))
    print(f"  Saved results to {out_path}")


def _plot_recovery(results: list[dict], output_dir: Path, methods: list[str]) -> None:
    """Plot w(θ) recovery for each configuration."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping plots")
        return

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    for r in results:
        source = r.get("source", "unknown")
        cfg = r.get("config", {})
        if hasattr(cfg, "level"):
            level, scenario = cfg.level, cfg.scenario
        else:
            level = cfg.get("level", "?")
            scenario = cfg.get("scenario", "?")

        fig, ax = plt.subplots(figsize=(7, 4))
        theta = np.asarray(r["theta"])
        ax.plot(theta, r["w_true"], "k-", lw=2, label="truth")
        ax.plot(theta, r["w_contaminated"], "r--", lw=1.5, label="contaminated")

        colors = {"OLS": "C0", "ISD-1": "C1", "ElasticNet": "C2"}
        for method in methods:
            key = f"w_recovered_{method}"
            if key in r:
                ax.plot(theta, r[key], color=colors.get(method, "C3"),
                        lw=1.5, ls="-.", label=f"recovered ({method})")

        ax.set_xscale("log")
        ax.set_xlabel("θ [deg]")
        ax.set_ylabel("w(θ)")
        ax.set_title(f"{source} | {level} | {scenario}")
        ax.legend(fontsize=8)
        ax.axhline(0, color="gray", lw=0.5)

        fname = f"wtheta_{source}_{level}_{scenario}.png"
        fig.savefig(plots_dir / fname, dpi=120, bbox_inches="tight")
        plt.close(fig)

    print(f"  Plots saved to {plots_dir}/")


def _calibrate_isd(catalog, templates, args, *, n_mocks: int = 30, cl_file=None,
                   orders=(1, 3), n_bins: int = 10, binning: str = "quantile"):
    """68th percentile of the ISD Delta chi^2 on contamination-free GLASS mocks.

    Returns ``(chi2_68, mock_fields)``: one threshold per order and the
    uncontaminated fields, the null of the ISD over-correction bias of w(theta).
    Returns ``None`` when ``n_mocks <= 0``, in which case the ISD threshold stays
    uncalibrated and ``run_decontamination`` warns.
    """
    if n_mocks <= 0:
        return None

    import healpy as hp
    from sys_mapping import (
        assign_template_values,
        compute_overdensity,
        isd_template_significance,
        measure_nz,
        pixelize_catalog,
    )

    print(f"    Calibrating ISD threshold on {n_mocks} systematic-free GLASS mocks...")
    t0 = time.perf_counter()

    gal = pixelize_catalog(catalog["ra"], catalog["dec"], args.nside)
    ran = pixelize_catalog(catalog["ra_rand"], catalog["dec_rand"], args.nside)
    delta_clean, good = compute_overdensity(gal, ran)
    delta_t = assign_template_values(templates, good)

    z = np.asarray(catalog.get("z", np.zeros(len(catalog["ra"]))))
    if np.ptp(z) > 0:
        z_edges, nz = measure_nz(z, float(z.min()), float(z.max()))
    else:
        z_edges, nz = np.array([0.0, 1.0]), np.array([float(len(z))])

    cl_input = None
    if cl_file:
        from sys_mapping import load_matched_cl
        cl_input = load_matched_cl(cl_file, nside=args.nside)
        if cl_input is None:
            raise FileNotFoundError(f"no matched spectrum in {cl_file}")
        print(f"    ISD null: matched spectrum from {cl_file}")
    else:
        print(f"    ISD null: parametric spectrum, cl_amplitude={args.cl_amplitude:g}")

    # The same seeds draw the same realisations for every order, and the binning
    # is the one the ISD step uses.
    chi2_68 = {}
    fields = None
    for order in orders:
        out = isd_template_significance(
            delta_clean, delta_t, good, args.nside,
            n_total=0, z_edges=z_edges, nz=nz,
            n_total_footprint=len(catalog["ra"]),
            n_mocks=n_mocks, n_bins=n_bins, poly_order=order, binning=binning,
            seed=args.seed, rand_factor=2, cl_input=cl_input,
            cl_amplitude=None if cl_input is not None else args.cl_amplitude,
            return_mocks=fields is None,
        )
        if fields is None:
            fields = out["mock_fields"]
        chi2_68[order] = np.percentile(out["delta_chi2_mocks"], 68, axis=0)
        print(f"    ISD-{order} chi2_68 = {np.array2string(chi2_68[order], precision=1)} "
              f"({time.perf_counter() - t0:.1f}s)")
    # The same seeds give the same realisations for every order, so one set of
    # fields serves as the null of the over-correction bias for every ISD method.
    return chi2_68, fields


def main() -> int:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    # All outputs for a given NSIDE go into a dedicated subdirectory so that
    # runs with different NSIDE values never overwrite each other.
    run_dir = output_dir / f"nside{args.nside:04d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "glass").mkdir(exist_ok=True)
    (run_dir / "uchuu").mkdir(exist_ok=True)
    print(f"Output directory: {run_dir}")

    from sys_mapping.glass_mocks import generate_glass_fullsky_mock, measure_nz
    from sys_mapping.simulation import (
        load_systematic_maps,
        apply_footprint_mask,
        load_uchuu_mock,
        make_contamination_grid,
    make_response_grid,
        run_wtheta_recovery,
        save_simulation_catalog,
        inject_systematics,
    )

    uchuu_rand = args.uchuu_data.replace("_DATA.fits", "_RAND.fits")
    catalogs: dict[str, dict] = {}

    # ── Step 1: Load Uchuu ────────────────────────────────────────────────────
    if not args.glass_only:
        _print_step(1, "Loading Uchuu mock catalog")
        if not os.path.exists(args.uchuu_data) or not os.path.exists(uchuu_rand):
            print(f"  ERROR: Uchuu catalogue not found ({args.uchuu_data} / {uchuu_rand}); "
                  "pass --glass-only to run without it.")
            return 1
        else:
            t0 = time.perf_counter()
            uchuu = load_uchuu_mock(args.uchuu_data, uchuu_rand)
            print(f"  Loaded {len(uchuu['ra']):,} galaxies in {time.perf_counter()-t0:.1f}s")
            catalogs["uchuu"] = uchuu

    # ── Step 2: Generate GLASS mock ───────────────────────────────────────────
    if not args.uchuu_only:
        _print_step(2, f"Generating GLASS full-sky mock (n={args.n_glass:,}, nside={args.nside})")
        if "uchuu" in catalogs:
            z_ref = catalogs["uchuu"]["z"]
        else:
            rng_ref = np.random.default_rng(args.seed)
            z_ref = rng_ref.uniform(0.05, 0.26, 50_000)

        z_edges, nz = measure_nz(z_ref, 0.05, 0.26, n_bins=20)
        t0 = time.perf_counter()
        glass_cat = generate_glass_fullsky_mock(
            nside=args.nside,
            n_total=args.n_glass,
            z_edges=z_edges,
            nz=nz,
            seed=args.seed,
            cl_amplitude=args.cl_amplitude,
        )
        print(f"  Generated {glass_cat['n_total']:,} galaxies in {time.perf_counter()-t0:.1f}s")
        catalogs["glass"] = glass_cat

    if args.dry_run:
        print("\nDry-run complete: catalogs prepared.")
        return 0

    # ── Step 3: Load systematic maps and derive footprint ─────────────────────
    _print_step(3, f"Loading LSDR10 systematic maps (NSIDE={args.nside})")
    t0 = time.perf_counter()
    templates, template_names, footprint = load_systematic_maps(args.syst_dir, nside=args.nside)
    n_sys = templates.shape[0]
    n_fp = int(footprint.sum())
    print(f"  Loaded {n_sys} maps: {template_names}  ({time.perf_counter()-t0:.1f}s)")
    print(f"  Footprint: {n_fp:,} / {len(footprint):,} pixels  "
          f"({100*n_fp/len(footprint):.1f}% of sky)")

    # Apply footprint to full-sky mocks (GLASS and Uchuu are both 4π sr catalogs)
    for _src in ("glass", "uchuu"):
        if _src not in catalogs:
            continue
        n_before = catalogs[_src]["n_total"] if "n_total" in catalogs[_src] else len(catalogs[_src]["ra"])
        catalogs[_src] = apply_footprint_mask(catalogs[_src], footprint, nside=args.nside)
        n_after = len(catalogs[_src]["ra"])
        n_rand_after = len(catalogs[_src]["ra_rand"])
        if "n_total" not in catalogs[_src]:
            catalogs[_src]["n_total"] = n_after
        print(f"  {_src.upper()} after footprint cut: {n_after:,} galaxies  "
              f"({n_before:,} → {n_after:,}), {n_rand_after:,} randoms")

    # ── Step 4: Contaminate, save, recover ────────────────────────────────────
    isd_kwargs = json.loads(args.isd_kwargs) if args.isd_kwargs else {}
    if args.responses:
        configs = make_response_grid(
            n_sys=n_sys, seed=args.seed,
            kinds=args.response_kinds, n_contaminated=args.n_contaminated)
    else:
        configs = make_contamination_grid(n_sys=n_sys, seed=args.seed)
    all_results: list[dict] = []

    for source_name, catalog in catalogs.items():
        _print_step(4, f"Running {len(configs)} contamination configs on {source_name}")
        source_dir = run_dir / source_name
        source_dir.mkdir(exist_ok=True)

        # ISD needs a mock-calibrated Delta chi^2_68 for its stopping rule.  The
        # null depends on the footprint, resolution and surface density but not on
        # the injected contamination, so it is computed once per mock source and
        # reused across all 9 configurations.
        cl_file = args.uchuu_null_cl_file if source_name == "uchuu" else args.isd_null_cl_file
        isd_orders = sorted({int(m.split("-")[1]) for m in args.methods if m.startswith("ISD-")})
        _cal = (_calibrate_isd(catalog, templates, args, n_mocks=args.isd_n_mocks,
                               cl_file=cl_file, orders=isd_orders,
                               n_bins=isd_kwargs.get("isd_n_bins", 10),
                               binning=isd_kwargs.get("isd_binning", "quantile"))
                if isd_orders else None)
        isd_chi2_68, isd_null_fields = _cal if _cal is not None else (None, None)
        if isd_chi2_68 is not None:
            (source_dir / "isd_chi2_68.json").write_text(json.dumps(
                {"template_names": list(template_names), "n_mocks": args.isd_n_mocks,
                 "null_spectrum": cl_file or f"cl_amplitude={args.cl_amplitude:g}",
                 **{f"ISD-{d}": v.tolist() for d, v in isd_chi2_68.items()}}, indent=2))

        for cfg_idx, config in enumerate(configs):
            method_kwargs = {}
            for m in args.methods:
                if m.startswith("ISD-"):
                    method_kwargs[m] = {**isd_kwargs, "isd_chi2_68":
                                        None if isd_chi2_68 is None
                                        else isd_chi2_68[int(m.split("-")[1])]}
                elif m.startswith("MCMC"):
                    method_kwargs[m] = {"nuts_n_warmup": args.nuts_warmup,
                                        "nuts_n_samples": args.nuts_samples}
                else:
                    method_kwargs[m] = {}
            label = (f"{config.level}_{config.scenario}_{config.shape}"
                     if config.responses else f"{config.level}_{config.scenario}")
            print(f"\n  [{cfg_idx+1:02d}/{len(configs)}] {source_name} | {label}")

            # Inject contamination
            weight_cont = inject_systematics(
                catalog["ra"], catalog["dec"],
                catalog["ra_rand"], catalog["dec_rand"],
                templates, config.a_true, config.b_true,
                nside=args.nside,
                responses=config.responses or None,
            )

            # Save contaminated catalog
            z = catalog.get("z", np.zeros(len(catalog["ra"])))
            out_fits = source_dir / f"{label}_seed{args.seed}.fits"
            save_simulation_catalog(catalog["ra"], catalog["dec"], z, weight_cont, config, out_fits)
            print(f"    Saved contaminated catalog → {out_fits}")

            # Run w(θ) recovery
            t0 = time.perf_counter()
            result = run_wtheta_recovery(
                catalog,
                templates,
                template_names,
                config,
                nside=args.nside,
                methods=args.methods,
                min_sep=args.min_sep,
                max_sep=args.max_sep,
                nbins=args.nbins,
                method_kwargs=method_kwargs,
                null_fields=isd_null_fields,
            )
            result["source"] = source_name
            elapsed = time.perf_counter() - t0
            print(f"    Recovery complete in {elapsed:.1f}s")

            # Print a quick summary of bias vs recovery
            theta = result["theta"]
            w_true = result["w_true"]
            w_cont = result["w_contaminated"]
            _scale = max(1e-3, float(np.max(np.abs(w_true))))
            cont_bias = float(np.mean(np.abs(w_cont - w_true) / _scale))
            print(f"    Mean |w_cont - w_true|/max|w_true| = {cont_bias:.3f}")
            for method in args.methods:
                key = f"w_recovered_{method}"
                if key in result:
                    w_rec = result[key]
                    rec_bias = float(np.mean(np.abs(w_rec - w_true) / _scale))
                    print(f"    {method:12s}: residual = {rec_bias:.3f}")
                key_d = f"w_debiased_{method}"
                if key_d in result:
                    rec_bias_d = float(np.mean(np.abs(result[key_d] - w_true) / _scale))
                    print(f"    {method + ' debiased':12s}: residual = {rec_bias_d:.3f}")

            all_results.append(result)

    # ── Step 5: Save JSON summary ──────────────────────────────────────────────
    _print_step(5, "Saving results summary")
    _save_results(all_results, run_dir)

    # ── Step 6: Plots ──────────────────────────────────────────────────────────
    _print_step(6, "Generating w(θ) recovery plots")
    _plot_recovery(all_results, run_dir, args.methods)

    print("\nAll done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
