"""lcenc input channels match MultiDESA's numpy transforms (imported read-only), and both models run a forward pass.

python test_lcenc.py      (GPU node, inside the torch apptainer image)
"""
import sys
import numpy as np
import torch
import lcenc
from data import load_series

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transforms.transforms import ACF, FFT, Compose, LombScargle, MovingAvg, Normalize, SigmaClip  # noqa: E402

flux = load_series("mimic")[0]
for r in (0, 1, 7):
    rel = np.asarray(flux[r], np.float64)

    x = rel[:lcenc.FAME_LEN] * lcenc.F0 + lcenc.F0
    t = Compose([MovingAvg(25), ACF(max_lag_day=None, max_len=lcenc.FAME_LEN),
                 LombScargle(seq_len=lcenc.FAME_LEN, method="fast", normalize=True, max_freq=2.0), Normalize(["std", "median"])])
    y, _, info = t(x, info={})
    ref = np.concatenate([y.reshape(2, -1), info["acf"], info["fft"]])
    got = lcenc.fame_channels(torch.tensor(rel[None, :lcenc.FAME_LEN], device="cuda"))[0].cpu().numpy()
    err = np.abs(got - ref).max(1) / np.abs(ref).max(1)
    print("fame  ", r, info.get("ls_method_used"), err)
    assert (err < 2e-3).all(), "fame channels differ from MultiDESA transforms"

    x = rel[:lcenc.Q_LEN] * lcenc.F0 + lcenc.F0
    x, _, _ = SigmaClip(sigma_upper=3.0, sigma_lower=10.0, max_iters=3)(x.astype(np.float32))
    t = Compose([ACF(max_lag_day=None, max_len=lcenc.Q_LEN, normalize=False), FFT(seq_len=lcenc.Q_LEN, normalize=False),
                 Normalize(["std", "median_centered"])])
    y, _, info = t(np.asarray(x, np.float64), info={})
    ref = np.concatenate([y.reshape(2, -1), info["acf"], info["fft"]])
    got = lcenc.causal_channels(torch.tensor(rel[None, :lcenc.Q_LEN], device="cuda"))[0].cpu().numpy()
    err = np.abs(got - ref).max(1) / np.abs(ref).max(1)
    print("causal", r, err)
    assert (err < 2e-3).all(), "causal channels differ from MultiDESA transforms"

for kind in ("fame", "causal"):
    m = lcenc.build(kind).cuda()
    x = torch.tensor(np.asarray(flux[:4]), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if kind == "fame":
            out = m(lcenc.fame_channels(x[:, :lcenc.FAME_LEN]), lcenc.fame_channels(x[:, -lcenc.FAME_LEN:]))
            print(kind, {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)})
            print(lcenc.fame_loss(out, torch.rand(4, 3, device="cuda"), 0.5))
        else:
            c = lambda q: lcenc.causal_channels(x[:, q * lcenc.Q_LEN:(q + 1) * lcenc.Q_LEN])
            out = m(c(0), physical=c(1), instrumental=c(0).roll(1, 0))
            print(kind, out["loss"])
    print(kind, sum(p.numel() for p in m.parameters()) / 1e6, "M params")
print("ok")
