#!/usr/bin/env python
"""Literature on masks around foreground sources, from the NASA ADS API.

Checks the references cited on docs/masks.rst (arXiv identifier to bibcode, title, first author,
journal), then runs topic queries, each sorted once by citations and once by date.
Writes records.json (full records with abstracts) and summary.json (queries and short entries).

    python scripts/masks/ads_mask_literature.py --out-dir ~/data/sys_mapping_masks/literature

Needs ADS_API_TOKEN in the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.adsabs.harvard.edu/v1/search/query"
FIELDS = ("bibcode,title,first_author,author_count,year,pub,volume,page,citation_count,"
          "abstract,doctype,identifier,doi")

#: references cited on docs/masks.rst, by arXiv identifier
CITED = {
    "Kitanidis2020": "1911.05714",
    "Zhou2023": "2208.08515",
    "Coupon2018": "1705.00622",
    "Lopez2025": "2512.14848",
    "Raichoor2021": "2007.09007",
    "Dey2019": "1804.08657",
    "DrlicaWagner2018": "1708.01531",
    "Reid2016": "1509.06529",
    "Ross2011": "1105.2320",
}

#: topic queries (ADS syntax, no personal names)
TOPICS = {
    "bright_star_mask_radius": 'abs:("bright star" AND mask* AND (radius OR radii) AND magnitude)',
    "density_around_stars": 'abs:(("galaxy density" OR "number density" OR overdensit* OR underdensit*) '
                            'AND ("around bright stars" OR "near bright stars" OR "around stars"))',
    "star_galaxy_xcorr_systematics": 'abs:(("star-galaxy" OR "stellar density") AND "cross-correlation" '
                                     'AND systematic* AND (clustering OR "angular correlation"))',
    "des_masks": 'abs:("Dark Energy Survey" AND (foreground OR "bright star") AND mask*)',
    "hsc_masks": 'abs:("Hyper Suprime-Cam" AND "bright star" AND mask*)',
    "kids_masks": 'abs:(KiDS AND mask* AND (stars OR "bright star" OR ghost*))',
    "desi_imaging_masks": 'abs:(DESI AND ("Legacy Surveys" OR imaging) AND mask* AND (Gaia OR Tycho OR "bright star"))',
    "euclid_masks": 'abs:(Euclid AND ("bright star" OR stellar) AND mask* AND (ghost* OR halo OR spike*))',
    "lsst_masks": 'abs:((LSST OR Rubin) AND ("bright star" OR foreground) AND mask*)',
    "mangle": 'abs:(mangle AND (polygon* OR "angular mask*"))',
    "healsparse": 'abs:(HealSparse OR "sparse HEALPix")',
    "ghosts_spikes": 'abs:(("diffraction spike*" OR "optical ghost*" OR "scattered light") AND mask* AND (survey OR catalog*))',
    "star_halo_photometry": 'abs:(("stellar halo" OR "extended PSF" OR "PSF wings") AND (deblend* OR "spurious" OR artefact* OR artifact*) AND galax*)',
}


def query(q: str, token: str, rows: int = 25, sort: str = "citation_count desc") -> list[dict]:
    params = urllib.parse.urlencode({"q": q, "fl": FIELDS, "rows": rows, "sort": sort})
    req = urllib.request.Request(f"{API}?{params}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["response"]["docs"]


def arxiv_id(doc: dict) -> str | None:
    for ident in doc.get("identifier", []):
        if ident.startswith("arXiv:"):
            return ident[len("arXiv:"):]
    return None


def short(doc: dict) -> dict:
    return {"bibcode": doc["bibcode"], "year": doc.get("year"), "first_author": doc.get("first_author"),
            "title": (doc.get("title") or [""])[0], "pub": doc.get("pub"),
            "citations": doc.get("citation_count"), "arxiv": arxiv_id(doc),
            "ads": f"https://ui.adsabs.harvard.edu/abs/{doc['bibcode']}/abstract"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=os.path.expanduser("~/data/sys_mapping_masks/literature"))
    ap.add_argument("--rows", type=int, default=25)
    args = ap.parse_args(argv)
    token = os.environ["ADS_API_TOKEN"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    records, summary = {}, {"cited": {}, "topics": {}}
    for key, aid in CITED.items():
        docs = query(f'identifier:"arXiv:{aid}"', token, rows=2)
        summary["cited"][key] = short(docs[0]) if docs else {"arxiv": aid, "error": "not found"}
        for d in docs:
            records[d["bibcode"]] = d
        time.sleep(0.3)
    for key, q in TOPICS.items():
        summary["topics"][key] = {"query": q}
        for label, sort in (("cited", "citation_count desc"), ("recent", "date desc")):
            docs = query(q, token, rows=args.rows, sort=sort)
            summary["topics"][key][label] = [short(d) for d in docs]
            for d in docs:
                records[d["bibcode"]] = d
            time.sleep(0.3)
    (out / "records.json").write_text(json.dumps(records, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for key, s in summary["cited"].items():
        print(f"{key:18s} {s.get('bibcode', '-'):20s} {s.get('first_author', '')!s:22.22s} "
              f"{s.get('title', s.get('error', ''))[:70]}")
    print(f"{len(records)} records in {out}")


if __name__ == "__main__":
    main()
