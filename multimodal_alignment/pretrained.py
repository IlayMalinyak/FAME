"""Load a released FAME checkpoint (Hugging Face Ilayk/FAME) as an inference module."""
import torch

from multimodal_alignment.evaluation.evaluate_alignment import _build_module_from_checkpoint

_PREFIX = "latent_backbone.input_projectors."


def load_fame(path, device="cpu"):
    """AlignmentModule in eval mode. Input dims are read from the checkpoint's input projectors."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["module_state_dict"]
    mods = ckpt["config"]["modalities"]
    dims = {m: sd[f"{_PREFIX}{m}.1.weight"].shape[1] for m in mods}
    return _build_module_from_checkpoint(ckpt, dims, torch.device(device)).eval()


if __name__ == "__main__":
    import sys
    m = load_fame(sys.argv[1])
    B = 2
    x = {k: torch.randn(B, m.config.modality_dims[k]) for k in m.config.modality_dims}
    with torch.no_grad():
        out = m(x, {k: torch.ones(B, dtype=torch.bool) for k in x}, aux=torch.zeros(B, 13))
    assert all(out.shared_tokens[k].shape == (B, 64) and out.residual_tokens[k].shape == (B, 192) for k in x)
    print("ok", sorted(out.shared_tokens))
