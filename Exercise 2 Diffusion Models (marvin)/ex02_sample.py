"""
Samples images from a trained checkpoint: a thin wrapper around `ex02_main.py --sample_only`.

The arguments the weights depend on (T, beta schedule, classifier-free guidance) are read from the args.json that
ex02_main.py stores next to every checkpoint, so only the checkpoint has to be given:

    python ex02_sample.py checkpoints/cos_ep150_cfg                # run folder or .../ckpt.pt
    python ex02_sample.py checkpoints/cos_ep150_cfg --w 0 2 5      # other guidance weights
    python ex02_sample.py checkpoints/DDPM --schedule linear       # checkpoint without args.json
"""
import argparse
import json
import os
from pathlib import Path

import ex02_main

# arguments the trained weights depend on: a different value would silently produce bad samples
MODEL_KEYS = ("timesteps", "schedule", "s_limit", "cfg")


def parse_args():
    parser = argparse.ArgumentParser(description="Sample images from a trained diffusion checkpoint "
                                                 "(wrapper around ex02_main.py --sample_only)")
    parser.add_argument("ckpt", type=Path, help="checkpoint file, or the run folder that contains ckpt.pt")
    # passed through to ex02_main.py: they change what is sampled or where it is stored, not the model
    parser.add_argument("--w", type=float, nargs="+", default=None,
                        help="guidance weights, cfg models only (default: those of the training run)")
    parser.add_argument("--run_name", type=str, default=None,
                        help="samples are saved to gen/<run_name> (default: name of the training run)")
    parser.add_argument("--no_cuda", action="store_true", help="sample on the CPU")
    model = parser.add_argument_group("model arguments", "taken from the checkpoint's args.json; "
                                      "only needed for checkpoints without one (otherwise they must match it)")
    model.add_argument("--timesteps", type=int, default=None)
    model.add_argument("--schedule", choices=["linear", "cosine", "sigmoid"], default=None)
    model.add_argument("--s_limit", type=float, default=None)
    model.add_argument("--cfg", action="store_true", default=None)
    return parser.parse_args()


def resolve_checkpoint(path: Path) -> Path:
    path = path.resolve()  # absolute, because run() is executed from the script folder
    if path.is_dir():
        path = path / "ckpt.pt"
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}")
    return path


def build_main_args(args, ckpt: Path) -> argparse.Namespace:
    """Returns the arguments of ex02_main.run() that sample from ckpt with the settings it was trained with."""
    main_args = ex02_main.parse_args(["--sample_only", "--load_ckpt", str(ckpt)])  # defaults of ex02_main.py
    given = {k: getattr(args, k) for k in MODEL_KEYS if getattr(args, k) is not None}

    config_path = ckpt.parent / "args.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        conflicts = [f"--{k} {v} (trained with {saved[k]})" for k, v in given.items() if k in saved and saved[k] != v]
        if conflicts:
            raise SystemExit(f"Arguments do not match the training run in {config_path}: " + ", ".join(conflicts))
        model_args = {**given, **{k: saved[k] for k in MODEL_KEYS if k in saved}}
        run_name, w = saved.get("run_name", ckpt.parent.name), saved.get("w")
    else:
        print(f"Warning: no args.json next to {ckpt}, using the given model arguments and the defaults of ex02_main.py")
        model_args, run_name, w = given, ckpt.parent.name, None

    vars(main_args).update(model_args)
    main_args.run_name = args.run_name or run_name
    main_args.no_cuda = args.no_cuda
    if args.w is not None:
        if not main_args.cfg:
            print("Note: --w is ignored, the checkpoint is not a classifier-free guidance model")
        main_args.w = args.w
    elif w is not None:
        main_args.w = w
    return main_args


if __name__ == "__main__":
    args = parse_args()
    ckpt = resolve_checkpoint(args.ckpt)
    main_args = build_main_args(args, ckpt)
    os.chdir(Path(__file__).resolve().parent)  # ex02_main.py writes to gen/ and checkpoints/ relative to the cwd
    print("Sampling with: " + ", ".join(f"{k}={getattr(main_args, k)}" for k in (*MODEL_KEYS, "w", "run_name")))
    ex02_main.run(main_args)
