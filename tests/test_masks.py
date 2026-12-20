"""Tests of sys_mapping.masks: geometry, profiles, radius criteria, fits, masks."""

import numpy as np
import healpy as hp
import pytest

from sys_mapping.masks import (
    REFERENCE_RELATIONS,
    CircularMask,
    RadialProfile,
    RadiusRelation,
    angular_separation,
    choose_radii,
    fit_radius_magnitude,
    radial_profiles_by_magnitude,
    radius_asymmetric,
    radius_significance,
    radius_threshold,
    stacked_radial_profile,
)

BOX = (20.0, 24.0, -2.0, 2.0)  # RA and Dec limits in degrees, 16 deg²


def uniform_box(rng, n, box=BOX):
    ra0, ra1, de0, de1 = box
    s0, s1 = np.sin(np.deg2rad([de0, de1]))
    return rng.uniform(ra0, ra1, n), np.rad2deg(np.arcsin(rng.uniform(s0, s1, n)))


def points_in_disc(rng, ra, dec, r_arcsec, n):
    """n points uniform in a small disc around (ra, dec)."""
    r = np.deg2rad(r_arcsec / 3600.0) * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    ddec = np.rad2deg(r * np.sin(phi))
    dra = np.rad2deg(r * np.cos(phi)) / np.cos(np.deg2rad(dec))
    return ra + dra, dec + ddec


def r_true(m):
    return 10 ** (3.3 - 0.1 * m)


@pytest.fixture(scope="module")
def field():
    rng = np.random.default_rng(42)
    gal = uniform_box(rng, 100_000)
    ran = uniform_box(rng, 300_000)
    inner = (BOX[0] + 0.2, BOX[1] - 0.2, BOX[2] + 0.2, BOX[3] - 0.2)
    src = uniform_box(rng, 600, inner)
    mag = rng.uniform(8.0, 14.0, 600)
    return rng, gal, ran, src, mag


@pytest.fixture(scope="module")
def contaminated(field):
    """Galaxies with an excess of +1 inside R_true(m) of every source."""
    rng, gal, ran, src, mag = field
    density = len(gal[0]) / 16.0  # deg⁻²
    extra_ra, extra_dec = [gal[0]], [gal[1]]
    for ra, dec, m in zip(*src, mag):
        r = r_true(m)
        n = rng.poisson(density * np.pi * (r / 3600.0) ** 2)
        a, d = points_in_disc(rng, ra, dec, r, n)
        extra_ra.append(a)
        extra_dec.append(d)
    return np.concatenate(extra_ra), np.concatenate(extra_dec)


EDGES = np.geomspace(20.0, 1500.0, 13)


# ---------------------------------------------------------------- geometry


def test_veto_matches_brute_force():
    rng = np.random.default_rng(0)
    ra, dec = uniform_box(rng, 5000)
    cra, cdec = uniform_box(rng, 30)
    rad = rng.uniform(100, 1500, 30)
    mask = CircularMask(cra, cdec, rad)
    sep = angular_separation(ra[:, None], dec[:, None], cra[None], cdec[None])
    brute = np.any(sep * 3600 < rad[None], axis=1)
    np.testing.assert_array_equal(mask.veto(ra, dec, chunk=7), brute)


def test_veto_empty_cases():
    m = CircularMask([10.0], [0.0], [0.0])
    assert not m.veto([10.0], [0.0]).any()
    assert len(CircularMask([1.0], [1.0], [10.0]).veto([], [])) == 0
    far = CircularMask([10.0], [0.0], [1.0])
    assert not far.veto([50.0], [20.0]).any()


def test_healpix_fraction_and_area_match_cap():
    r_deg = 1.5
    m = CircularMask([30.0, 200.0], [10.0, -40.0], [r_deg * 3600] * 2)
    cap = 2 * np.pi * (1 - np.cos(np.deg2rad(r_deg))) * (180 / np.pi) ** 2
    f = m.healpix_fraction(32, 1024)
    lost = np.sum(1 - f) * hp.nside2pixarea(32, degrees=True)
    assert abs(lost / (2 * cap) - 1) < 0.01
    assert abs(m.area(1024) / (2 * cap) - 1) < 0.01
    fp = np.zeros(hp.nside2npix(32), bool)
    fp[:100] = True
    g = m.healpix_fraction(32, 512, footprint=fp)
    assert np.all(g[~fp] == hp.UNSEEN)
    with pytest.raises(ValueError):
        m.healpix_fraction(32, 48)


def test_overlapping_circles_count_once():
    m = CircularMask([30.0, 30.0], [10.0, 10.0], [3600.0, 3600.0],
                     mag=[5.0, 7.0])
    single = CircularMask([30.0], [10.0], [3600.0])
    assert m.area(1024) == pytest.approx(single.area(1024))
    a = m.area_vs_mag_max([4.0, 6.0, 8.0], 1024)
    assert a[0] == 0
    assert a[1] == pytest.approx(a[2])
    assert a[2] == pytest.approx(single.area(1024))


def test_area_vs_mag_max_monotonic():
    rng = np.random.default_rng(3)
    ra, dec = uniform_box(rng, 200)
    mag = rng.uniform(6, 16, 200)
    m = CircularMask.from_catalogue(ra, dec, mag, REFERENCE_RELATIONS["legacypipe_medium"])
    grid = np.arange(6, 16.5, 1.0)
    a = m.area_vs_mag_max(grid, 4096)
    assert np.all(np.diff(a) >= 0)
    assert a[-1] == pytest.approx(m.area(4096))
    with pytest.raises(ValueError):
        CircularMask([1.0], [1.0], [1.0]).area_vs_mag_max(grid)
    assert np.all(CircularMask([1.0], [1.0], [0.0], mag=[5.0]).area_vs_mag_max(grid) == 0)
    assert CircularMask([1.0], [1.0], [0.0]).area() == 0


def test_from_catalogue_union_subset_and_io(tmp_path):
    ra, dec, mag = np.array([1.0, 2.0, 3.0]), np.zeros(3), np.array([8.0, 12.0, 17.0])
    rel = fit_radius_magnitude([8, 12, 16], [100, 30, 10])
    m = CircularMask.from_catalogue(ra, dec, mag, rel, mag_max=16, mag_min=9,
                                    meta={"epoch": "LSDR11"})
    assert len(m) == 1 and m.mag[0] == 12.0
    assert m.radius_arcsec[0] == pytest.approx(rel(12.0))
    u = CircularMask.union(m, CircularMask([5.0], [5.0], [3.0]))
    assert len(u) == 2 and np.isnan(u.mag[1])
    assert len(u.subset(u.ra > 4)) == 1
    path = tmp_path / "mask.fits"
    m.write(str(path))
    back = CircularMask.read(str(path))
    np.testing.assert_allclose(back.radius_arcsec, m.radius_arcsec)
    assert back.meta["epoch"] == "LSDR11"
    assert RadiusRelation.from_dict(back.meta["relation"])(12.0) == pytest.approx(rel(12.0))
    plain = CircularMask([1.0], [1.0], [5.0], meta={"a": np.float64(2.0), "b": np.arange(2)})
    plain.write(str(tmp_path / "plain.fits"))
    assert CircularMask.read(str(tmp_path / "plain.fits")).mag is None
    with pytest.raises(TypeError):
        CircularMask([1.0], [1.0], [5.0], meta={"x": object()}).write(str(tmp_path / "x.fits"))


# ---------------------------------------------------------------- profiles


def test_null_profile_gives_zero_radius(field):
    _, gal, ran, src, _ = field
    prof = stacked_radial_profile(*src, *gal, *ran, np.geomspace(60, 1500, 8),
                                  n_patches=20)
    assert prof.cov.shape == (7, 7)
    chi = prof.delta / prof.sigma
    assert np.all(np.abs(chi) < 4)
    assert radius_significance(prof, nsigma=4)[0] == 0.0
    assert radius_threshold(prof)[0] == 0.0


def test_excess_radius_recovered(field, contaminated):
    _, _, ran, src, mag = field
    profs = radial_profiles_by_magnitude(*src, mag, *contaminated, *ran, EDGES,
                                         mag_edges=[8, 10, 12, 14], n_patches=15,
                                         normalisation="outer")
    tab = choose_radii(profs)
    for row in tab:
        lo, hi = r_true(row["mag_hi"]), r_true(row["mag_lo"])
        step = EDGES[1] / EDGES[0]
        for meth in ("threshold", "asymmetric", "significance"):
            r = row[f"R_{meth}"]
            assert lo / step < r < hi * step, (meth, row["mag_lo"], r)
        assert np.isfinite(row["R_threshold_err"])
        assert not row["flag_threshold"]


def test_outer_normalisation(field, contaminated):
    """Sources in an inner box see a denser field than the full box: the
    global norm leaves a far offset, the outer norm removes it."""
    _, gal, ran, src, mag = field
    prof = stacked_radial_profile(*src, *contaminated, *ran, EDGES)
    assert prof.delta[-1] > 0.02
    outer = stacked_radial_profile(*src, *contaminated, *ran, EDGES,
                                   normalisation="outer", n_patches=10)
    assert abs(outer.delta[-1]) < 0.02
    with pytest.raises(ValueError):
        stacked_radial_profile(*src, *contaminated, *ran, EDGES, normalisation="x")


def test_deficit_is_caught(field):
    rng, gal, ran, src, mag = field
    bright = mag < 10
    hole = CircularMask(src[0][bright], src[1][bright], 400.0)
    keep = ~hole.veto(*gal)
    prof = stacked_radial_profile(src[0][bright], src[1][bright],
                                  gal[0][keep], gal[1][keep], *ran, EDGES)
    assert np.nanmin(prof.delta) < -0.9
    for fn in (radius_threshold, radius_asymmetric):
        r = fn(prof)[0]
        assert 400 / 1.5 < r < 400 * 1.5


def test_outer_edge_too_small_is_flagged(field, contaminated):
    _, _, ran, src, mag = field
    prof = stacked_radial_profile(*src, *contaminated, *ran,
                                  np.geomspace(20, 60, 4))
    r, err, flag = radius_threshold(prof)
    assert np.isnan(r) and flag


def test_profile_without_sources_and_exclude(field):
    _, gal, ran, src, _ = field
    prof = stacked_radial_profile([], [], *gal, *ran, EDGES)
    assert prof.n_src == 0 and np.all(np.isnan(prof.delta))
    tab = choose_radii([prof], methods=("threshold",))
    assert np.isnan(tab["R_threshold"][0])
    ex = CircularMask(src[0][:5], src[1][:5], 300.0)
    w = np.ones(len(gal[0]))
    prof = stacked_radial_profile(src[0][:5], src[1][:5], *gal, *ran, EDGES,
                                  gal_w=w, ran_w=np.ones(len(ran[0])), exclude=ex)
    inside = prof.r_mid < 250
    assert np.all(prof.dr[inside] == 0) and np.all(np.isnan(prof.delta[inside]))


def test_iterative_removes_bright_halo_from_faint_bin():
    rng = np.random.default_rng(7)
    gal = uniform_box(rng, 100_000)
    ran = uniform_box(rng, 300_000)
    inner = (BOX[0] + 0.3, BOX[1] - 0.3, BOX[2] + 0.3, BOX[3] - 0.3)
    bra, bdec = uniform_box(rng, 40, inner)
    # bright stars at G = 6 with an excess of +2 out to 900 arcsec
    extra = [points_in_disc(rng, a, d, 900.0, rng.poisson(2 * 6250 * np.pi * 0.25 ** 2))
             for a, d in zip(bra, bdec)]
    gra = np.concatenate([gal[0]] + [e[0] for e in extra])
    gdec = np.concatenate([gal[1]] + [e[1] for e in extra])
    # faint stars at G = 14, clean, but half of them near a bright star
    fra, fdec = uniform_box(rng, 400, inner)
    near = points_in_disc(rng, np.repeat(bra, 5), np.repeat(bdec, 5), 500.0, 200)
    fra[:200], fdec[:200] = near
    sra, sdec = np.r_[bra, fra], np.r_[bdec, fdec]
    smag = np.r_[np.full(40, 6.0), np.full(400, 14.0)]
    kw = dict(mag_edges=[5, 7, 15], n_patches=None)
    plain = radial_profiles_by_magnitude(sra, sdec, smag, gra, gdec, *ran, EDGES, **kw)
    itr = radial_profiles_by_magnitude(sra, sdec, smag, gra, gdec, *ran, EDGES,
                                       iterative=True, **kw)
    assert radius_threshold(plain[1])[0] > 100 or np.isnan(radius_threshold(plain[1])[0])
    assert itr[0].meta["exclusion_radius"] > 600
    assert radius_significance(itr[1], nsigma=4)[0] < 100
    assert np.nanmax(np.abs(itr[1].delta[itr[1].r_mid > 100])) < 0.1


def test_equal_count_bins_and_iterative_outer_edge(field, contaminated):
    _, _, ran, src, mag = field
    profs = radial_profiles_by_magnitude(*src, mag, *contaminated, *ran,
                                         np.geomspace(20, 60, 4), n_bins=3,
                                         iterative=True)
    assert [p.n_src for p in profs] == [200, 200, 200]
    assert profs[0].meta["exclusion_radius"] == 60.0
    with pytest.raises(ValueError):
        radial_profiles_by_magnitude(*src, mag, *contaminated, *ran, EDGES)


# ---------------------------------------------------------------- relations


def test_reference_relations():
    assert REFERENCE_RELATIONS["legacypipe_medium"](10.0) == pytest.approx(
        1630 * 1.396 ** -10)
    assert REFERENCE_RELATIONS["legacypipe_bright"](10.0) == pytest.approx(
        815 * 1.396 ** -10)
    assert REFERENCE_RELATIONS["hsc_arcturus"](8.0) == pytest.approx(
        708.9 * np.exp(-8 / 8.41))
    assert REFERENCE_RELATIONS["eboss_gaia"](10.0) == pytest.approx(10 ** 1.62)
    assert REFERENCE_RELATIONS["desi_lrg_south"](10.0) == pytest.approx(58.0)
    for rel in REFERENCE_RELATIONS.values():
        assert rel.reference


def test_fit_loglinear_recovers_parameters():
    rng = np.random.default_rng(5)
    g = np.linspace(6, 16, 21)
    r = 10 ** (3.0 - 0.12 * g)
    err = 0.05 * r
    noisy = r * 10 ** rng.normal(0, 0.05 / np.log(10), g.size)
    rel = fit_radius_magnitude(np.r_[g, 17.0], np.r_[noisy, 0.0], np.r_[err, 1.0])
    sig = np.sqrt(np.diag(rel.cov))
    assert abs(rel.params["a"] - 3.0) < 4 * sig[0]
    assert abs(rel.params["b"] + 0.12) < 4 * sig[1]
    with pytest.raises(ValueError):
        fit_radius_magnitude([10.0], [5.0])


def test_fit_broken_and_nodes():
    g = np.linspace(4, 16, 25)
    true = RadiusRelation("broken", {"a": 2.0, "b_bright": -0.25,
                                     "b_faint": -0.08, "m_break": 9.0})
    rel = fit_radius_magnitude(g, true(g), form="broken")
    assert rel.params["m_break"] == pytest.approx(9.0, abs=0.2)
    assert rel.params["b_bright"] == pytest.approx(-0.25, abs=0.01)
    hsc = REFERENCE_RELATIONS["hsc_arcturus"](g)
    fixed = fit_radius_magnitude(g, hsc, form="broken", m_break=9.0)
    assert fixed.params["m_break"] == 9.0
    nodes = fit_radius_magnitude([12.0, 8.0], [20.0, 100.0], form="nodes",
                                 r_min=30.0, r_max=90.0)
    assert nodes(8.0) == 90.0 and nodes(12.0) == 30.0
    assert nodes(10.0) == pytest.approx(np.sqrt(2000.0))
    back = RadiusRelation.from_dict(nodes.to_dict())
    assert back(10.0) == pytest.approx(nodes(10.0))
    with pytest.raises(ValueError):
        fit_radius_magnitude(g[:3], hsc[:3], form="broken")
    with pytest.raises(ValueError):
        fit_radius_magnitude(g, hsc, form="spline")
    with pytest.raises(ValueError):
        RadiusRelation("spline", {})(10.0)


def test_criteria_on_handmade_profile():
    r = np.array([10.0, 20.0, 40.0, 80.0])
    prof = RadialProfile(None, r, None, None, 1, 1, 1,
                         np.array([-0.5, 0.08, np.nan, 0.0]), np.full(4, 0.01))
    assert radius_threshold(prof)[0] == pytest.approx(
        10 ** (1 + 0.4 / 0.42 * np.log10(2)))
    # +0.08 violates the asymmetric excess limit of 0.05
    assert radius_asymmetric(prof)[0] > 20.0
    assert radius_significance(prof, nsigma=3)[0] > 20.0


def test_mangle_round_trip_and_pixelised_pieces(tmp_path):
    rng = np.random.default_rng(5)
    ra, dec = uniform_box(rng, 50)
    m = CircularMask(ra, dec, rng.uniform(20, 600, 50))
    path = tmp_path / "m.ply"
    m.to_mangle(str(path))
    back = CircularMask.from_mangle(str(path))
    assert np.allclose(back.ra, m.ra, atol=1e-9)
    assert np.allclose(back.dec, m.dec, atol=1e-9)
    assert np.allclose(back.radius_arcsec, m.radius_arcsec, rtol=1e-7)
    # a pixelised file splits a circle into pieces sharing its id and first cap,
    # and a complement cap (negative value) is skipped
    text = path.read_text().splitlines()
    piece = [text[1], text[2], " 0.0 0.0 1.0 0.125"]
    piece[0] = piece[0].replace("( 1 caps", "( 2 caps")
    comp = ["polygon 999 ( 1 caps, 1 weight, 0 pixel, 0.1 str):", " 1.0 0.0 0.0 -0.01"]
    (tmp_path / "p.ply").write_text("\n".join(["52 polygons"] + text[1:] + piece + comp) + "\n")
    pix = CircularMask.from_mangle(str(tmp_path / "p.ply"))
    assert len(pix) == 50 and pix.meta["n_polygons"] == 52 and pix.meta["n_skipped"] == 1
    (tmp_path / "e.ply").write_text("0 polygons\n")
    assert len(CircularMask.from_mangle(str(tmp_path / "e.ply"))) == 0


def test_veto_matches_pymangle(tmp_path):
    pymangle = pytest.importorskip("pymangle")
    rng = np.random.default_rng(6)
    ra, dec = uniform_box(rng, 40)
    m = CircularMask(ra, dec, rng.uniform(300, 3000, 40))
    m.to_mangle(str(tmp_path / "m.ply"))
    pra, pdec = uniform_box(rng, 50_000)
    inside = pymangle.Mangle(str(tmp_path / "m.ply")).contains(pra, pdec).astype(bool)
    assert np.array_equal(inside, m.veto(pra, pdec))


def test_profiles_by_class_and_mask_per_class(field):
    """Two star classes, one with a 1.5 times larger excess ring: the radii follow it."""
    rng = np.random.default_rng(8)
    _, (gal_ra, gal_dec), (ran_ra, ran_dec), _, _ = field
    n = 600
    s_ra, s_dec = uniform_box(rng, n, (20.5, 23.5, -1.5, 1.5))
    s_mag = rng.uniform(9, 13, n)
    cls = np.where(rng.uniform(size=n) < 0.5, "blue", "red")
    scale = np.where(cls == "red", 1.5, 1.0)
    extra = [points_in_disc(rng, a, d, s * r_true(m), rng.poisson(80))
             for a, d, m, s in zip(s_ra, s_dec, s_mag, scale)]
    g_ra = np.concatenate([gal_ra] + [e[0] for e in extra])
    g_dec = np.concatenate([gal_dec] + [e[1] for e in extra])
    edges = np.geomspace(5, 1200, 18)
    profs = radial_profiles_by_magnitude(s_ra, s_dec, s_mag, g_ra, g_dec, ran_ra, ran_dec,
                                         edges, mag_edges=[9, 11, 13], src_class=cls,
                                         iterative=True, normalisation="outer")
    tab = choose_radii(profs, methods=("threshold",))
    assert list(tab["class"]) == [profs[0].meta["class"], profs[1].meta["class"]] * 2
    for lo in (9.0, 11.0):
        r = {c: tab["R_threshold"][(tab["mag_lo"] == lo) & (tab["class"] == c)][0]
             for c in ("blue", "red")}
        assert r["red"] > 1.2 * r["blue"]
    rel = {"blue": REFERENCE_RELATIONS["legacypipe_medium"],
           "red": lambda m: 2 * REFERENCE_RELATIONS["legacypipe_medium"](m)}
    mask = CircularMask.from_catalogue(s_ra, s_dec, s_mag, rel, src_class=cls)
    assert len(mask) == n and "blue" in mask.meta["relation"]
    red = cls == "red"
    assert np.allclose(mask.radius_arcsec[red[np.isfinite(s_mag)]],
                       2 * REFERENCE_RELATIONS["legacypipe_medium"](s_mag[red]))
    with pytest.raises(ValueError):
        CircularMask.from_catalogue(s_ra, s_dec, s_mag, rel)
    with pytest.raises(ValueError):
        radial_profiles_by_magnitude(s_ra, s_dec, s_mag, g_ra, g_dec, ran_ra, ran_dec,
                                     edges, mag_edges=[9, 13], src_class=cls[:-1])
