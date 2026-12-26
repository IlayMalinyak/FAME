"""Kepler FITS-header columns of kepler_dr25_meta_data.csv / kepler_hdf5.csv.

In both tables the header block (SIMPLE ... last column: OBJECT, KEPLERID, RA_OBJ, DEC_OBJ, KMAG, TEFF, LOGG, ...) sits on
another star's row for about half the rows (KEPLERID != KID).
KID and data_file_path are right; the header block is re-keyed on KEPLERID, the star it was read from.
"""
import pandas as pd


def realign_kepler_header(df, extra=None):
    """extra: a second table with the same header block (the DR25 meta table holds headers the hdf5 table lacks)."""
    hdr = [c for c in df.columns[list(df.columns).index("SIMPLE"):] if c != "ID"]
    src = df[hdr] if extra is None else pd.concat([df[hdr], extra[[c for c in hdr if c in extra.columns]]])
    h = src.dropna(subset=["KEPLERID"]).drop_duplicates("KEPLERID").set_index("KEPLERID", drop=False)
    out = df.copy()
    for c in hdr:
        out[c] = out["KID"].map(h[c])
    n = int((df["KEPLERID"] != df["KID"]).sum())
    print(f"[kepler-header] re-keyed {len(hdr)} header columns on KEPLERID: {n} of {len(df)} rows were misaligned, "
          f"{int(out['KEPLERID'].isna().sum())} KIDs have no header row", flush=True)
    assert (out["KEPLERID"].dropna() == out.loc[out["KEPLERID"].notna(), "KID"]).all()
    return out
