"""Hiera visual features of an OmniMouse checkpoint on the few_shot repo's video chunks.

Input: few_shot's src/export_video_chunks.py files (raw 60-frame chunks of one session at 36 x 64,
their chunk ids, the session's raw blank-screen value), one or more per run. The chunks are normalized as
OmniMouse's screen data (the experiment's normalization means / stds) and run through the
checkpoint's HieraFeatureExtractor alone (its `hiera.*` weights; projected to d_model).

Per chunk and per cutoff c (an input frame index, --first-cutoff to the last frame), the feature
map (d_model, h, w) of the latest Hiera token whose receptive field ends at or before c (by
HieraFeatureExtractor.final_feat_timestamps), in two modes:
- offline: the whole chunk is visible (one forward pass per chunk);
- causal: frames after c are replaced by the blank screen before Hiera sees the chunk (one pass
  per cutoff). Hiera's attention mixes the whole chunk, so this is the only way to keep later
  frames out.
--modes picks which (default both).
A response frame t read at lag l uses cutoff t - l, so one export serves every lag whose cutoffs
are covered.

Checks, logged and saved: causal at the last frame equals offline (nothing to hide), and the causal
features at a cutoff don't change when the original frames after it are replaced by noise.

Saved with torch.save, one file per chunks file (--output for a single one, else
--output-dir/<experiment>_<chunks file stem>.pt): {context,target}_chunk_ids,
{context,target}_<mode> (n, cutoffs, d, h, w; float16) per mode, cutoffs, token_index,
token_last_frame, and the settings.

Usage (from the repo root, PROJECT_ROOT set):
    python scripts/export_few_shot_features.py --chunks <few_shot>/outputs/video_chunks/dynamic_L_seed1_val.npz \\
        --hf-repo the-enigma-project/omnimouse-5M --experiment omnimouse_5M --output features.pt
    python scripts/export_few_shot_features.py --chunks <few_shot>/outputs/video_chunks/dynamic_L_seed1_train/*.npz \\
        --checkpoint-dir <dir> --experiment few_shot_5M_n8 --first-cutoff 30 --modes causal --output-dir <dir>
"""

import argparse
import os

import hydra
import numpy as np
import torch

# omnimouse.utils before omnimouse.modeling, as the train entry point imports them: the other order is a
# circular import (utils -> distributed.utils -> modeling.Model while modeling is half-initialized).
from omnimouse.utils.config_utils import compose_omnimouse_config  # isort: skip
from omnimouse.modeling.model import HieraFeatureExtractor  # isort: skip


def build_hiera(config) -> HieraFeatureExtractor:
    """The HieraFeatureExtractor of OmniMouseModel for these OmniMouseArgs (as modeling/model.py builds it)."""
    return HieraFeatureExtractor(
        input_size=(config.num_frames_per_block, *config.video_resolution),
        num_heads=config.hiera_num_heads,
        embed_dim=config.hiera_embed_dim,
        stages=config.hiera_stages,
        q_pool=config.hiera_q_pool,
        in_chans=(
            config.video_channels + config.behavior_channels if config.behavior_as_channels else config.video_channels
        ),
        q_stride=config.hiera_q_stride,
        mask_unit_size=config.hiera_mask_unit_size,
        patch_kernel=config.hiera_patch_kernel,
        patch_stride=config.hiera_patch_stride,
        patch_padding=config.hiera_patch_padding,
        sep_pos_embed=config.hiera_sep_pos_embed,
        drop_path_rate=config.hiera_drop_path_rate,
        mlp_ratio=config.hiera_mlp_ratio,
        feature_dim=config.d_model,
        norm_eps=config.norm_eps,
    )


def load_hiera_weights(hiera: HieraFeatureExtractor, checkpoint_dir: str) -> None:
    """The checkpoint's `hiera.*` weights (rank_0.ckpt holds every shared parameter), strictly."""
    checkpoint = torch.load(os.path.join(checkpoint_dir, "rank_0.ckpt"), map_location="cpu", weights_only=False)
    state = {k.removeprefix("_orig_mod."): v for k, v in checkpoint["state_dict"].items()}
    hiera.load_state_dict({k[len("hiera.") :]: v for k, v in state.items() if k.startswith("hiera.")}, strict=True)


def token_for_cutoffs(
    hiera: HieraFeatureExtractor, n_frames: int, cutoffs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(token index, its last input frame) per cutoff: the latest token whose receptive field ends
    at or before the cutoff."""
    last_frames = hiera.final_feat_timestamps(torch.arange(n_frames, dtype=torch.float32)[None])[0].numpy()
    tokens = np.array([np.flatnonzero(last_frames <= c).max(initial=-1) for c in cutoffs])
    if (tokens < 0).any():
        raise ValueError(f"no token ends at or before cutoff {cutoffs[tokens < 0][0]}: raise --first-cutoff")
    return tokens, last_frames[tokens]


@torch.no_grad()
def feature_maps(hiera: HieraFeatureExtractor, screens: torch.Tensor) -> torch.Tensor:
    """(batch, tokens, d, h, w) features of screens (batch, 1, frames, height, width)."""
    timestamps = torch.arange(screens.shape[2], dtype=torch.float32, device=screens.device).expand(len(screens), -1)
    features, _ = hiera(screens, timestamps)
    t, h, w = hiera.final_feat_shape
    return features.view(len(screens), t, h, w, -1).permute(0, 1, 4, 2, 3)


def blank_after(screens: torch.Tensor, cutoff: int, blank: float) -> torch.Tensor:
    """screens (batch, 1, frames, h, w) with every frame after `cutoff` set to `blank`."""
    masked = screens.clone()
    masked[:, :, cutoff + 1 :] = blank
    return masked


MODES = ("offline", "causal")


@torch.no_grad()
def export(
    hiera, screens: np.ndarray, cutoffs, tokens, blank: float, mean: float, std: float, batch_size: int, device, modes
) -> dict:
    """{mode: features (n, cutoffs, d, h, w)} of raw screens (n, frames, height, width), for each of modes."""
    features = {mode: [] for mode in modes}
    for start in range(0, len(screens), batch_size):
        batch = (torch.from_numpy(screens[start : start + batch_size]).float().to(device)[:, None] - mean) / std
        if "offline" in modes:
            features["offline"].append(feature_maps(hiera, batch)[:, tokens].half().cpu())
        if "causal" in modes:
            per_cutoff = [feature_maps(hiera, blank_after(batch, c, blank))[:, k] for c, k in zip(cutoffs, tokens)]
            features["causal"].append(torch.stack(per_cutoff, dim=1).half().cpu())
    return {mode: torch.cat(parts) for mode, parts in features.items()}


@torch.no_grad()
def checks(hiera, screens: np.ndarray, cutoffs, tokens, blank: float, mean: float, std: float, device) -> dict:
    """Max absolute differences: causal at the last frame vs offline, and causal features at the
    middle cutoff with the original later frames vs with noise there."""
    batch = (torch.from_numpy(screens[:4]).float().to(device)[:, None] - mean) / std
    last = feature_maps(hiera, blank_after(batch, int(cutoffs[-1]), blank))[:, tokens[-1]]
    offline = feature_maps(hiera, batch)[:, tokens[-1]]
    i = len(cutoffs) // 2
    noisy = batch.clone()
    noisy[:, :, cutoffs[i] + 1 :] = torch.randn_like(noisy[:, :, cutoffs[i] + 1 :])
    original = feature_maps(hiera, blank_after(batch, int(cutoffs[i]), blank))[:, tokens[i]]
    with_noise = feature_maps(hiera, blank_after(noisy, int(cutoffs[i]), blank))[:, tokens[i]]
    return {
        "check_last_cutoff_vs_offline": (last - offline).abs().max().item(),
        "check_suffix_invariance": (original - with_noise).abs().max().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", nargs="+", required=True, help="few_shot's export_video_chunks.py .npz files")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint-dir", help="A checkpoint directory holding rank_0.ckpt.")
    weights.add_argument(
        "--hf-repo", help="A Hugging Face model repo with rank_*.ckpt, e.g. the-enigma-project/omnimouse-5M."
    )
    parser.add_argument("--experiment", required=True, help="The checkpoint's experiment config, e.g. omnimouse_5M.")
    parser.add_argument(
        "--first-cutoff", type=int, default=24, help="First cutoff frame (30 scored frames, 6 frames of lag)."
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-chunks", type=int, default=None, help="Only the first N context and target chunks (smoke test)."
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", help="The feature file of a single --chunks file.")
    output.add_argument("--output-dir", help="One <experiment>_<chunks file stem>.pt per --chunks file.")
    args = parser.parse_args()
    if args.output and len(args.chunks) > 1:
        parser.error("several --chunks files need --output-dir")

    checkpoint_dir = args.checkpoint_dir
    if args.hf_repo:
        from huggingface_hub import snapshot_download

        checkpoint_dir = snapshot_download(repo_id=args.hf_repo, allow_patterns=["rank_*.ckpt"])

    _, cfg = compose_omnimouse_config(
        os.environ["PROJECT_ROOT"],
        "train",
        run_name="few_shot_feature_export",
        experiment_override=args.experiment,
        print_config=False,
    )
    model_config = hydra.utils.instantiate(cfg.model)
    normalization = cfg.data.train_dataset.modality_config.screen.transforms.normalization
    (mean,), (std,) = normalization.means, normalization.stds

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hiera = build_hiera(model_config)
    load_hiera_weights(hiera, checkpoint_dir)
    hiera.to(device).eval()

    for chunks_file in args.chunks:
        output = args.output or os.path.join(
            args.output_dir, f"{args.experiment}_{os.path.splitext(os.path.basename(chunks_file))[0]}.pt"
        )
        export_file(hiera, chunks_file, output, args, checkpoint_dir, mean, std, device)


def export_file(hiera, chunks_file: str, output: str, args, checkpoint_dir: str, mean: float, std: float, device):
    """The features of one export_video_chunks.py file, saved to output."""
    chunks = np.load(chunks_file)
    n_frames = chunks["target_screens"].shape[1]
    cutoffs = np.arange(args.first_cutoff, n_frames)
    tokens, token_last_frame = token_for_cutoffs(hiera, n_frames, cutoffs)
    blank = (float(chunks["blank_value"]) - mean) / std
    print(
        f"{chunks_file}: cutoffs {cutoffs[0]}..{cutoffs[-1]}, tokens {tokens[0]}..{tokens[-1]}, "
        f"feature shape {hiera.final_feat_shape}, modes {args.modes}",
        flush=True,
    )

    result = {
        "experiment": args.experiment,
        "checkpoint": args.hf_repo or checkpoint_dir,
        "chunks_file": chunks_file,
        "data_key": str(chunks["data_key"]),
        "normalization": (mean, std),
        "blank_value": float(chunks["blank_value"]),
        "modes": list(args.modes),
        "cutoffs": cutoffs,
        "token_index": tokens,
        "token_last_frame": token_last_frame,
    }
    for part in ("context", "target"):
        ids, screens = chunks[f"{part}_chunk_ids"], chunks[f"{part}_screens"]
        if args.max_chunks:
            ids, screens = ids[: args.max_chunks], screens[: args.max_chunks]
        features = export(hiera, screens, cutoffs, tokens, blank, mean, std, args.batch_size, device, args.modes)
        result.update({f"{part}_chunk_ids": ids, **{f"{part}_{mode}": f for mode, f in features.items()}})
        shape = tuple(next(iter(features.values())).shape)
        print(f"{part}: {len(ids)} chunks, features {shape}", flush=True)
    result.update(checks(hiera, chunks["target_screens"], cutoffs, tokens, blank, mean, std, device))
    print({k: v for k, v in result.items() if k.startswith("check_")})
    if result["check_suffix_invariance"] > 1e-4:
        raise RuntimeError(
            f"causal features changed with the frames after the cutoff: {result['check_suffix_invariance']}"
        )

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    torch.save(result, output)
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    main()
