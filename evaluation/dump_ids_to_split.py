"""Every star in a probe --dump-subsamples file -> a one-fold split parquet for build_training_master. Usage: <dump.npz> <out.parquet>"""
import sys, numpy as np, pandas as pd
z = np.load(sys.argv[1], allow_pickle=True)
ids = np.unique(np.concatenate([z[k] for k in z.files if k.endswith("__ids")]).astype("int64"))
print("[prep] stars in the dump:", len(ids))
pd.DataFrame({"gaia_source_id": ids, "fold_full": "probe"}).to_parquet(sys.argv[2], index=False)
