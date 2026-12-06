"""Re-save the official EfficientLoFTR checkpoint as a plain state_dict.

The official file pickles a Lightning callback, so newer PyTorch refuses it with
weights_only=True. The converted file loads with torch.load(path, weights_only=True).

  python scripts/convert_checkpoint.py weights/eloftr_outdoor.ckpt weights/eloftr_outdoor_state.pt
"""
import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.match_pairs import load_checkpoint  # noqa: E402
from src.loftr import LoFTR, full_default_cfg  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('src', type=Path)
    parser.add_argument('dst', type=Path)
    args = parser.parse_args()

    state = load_checkpoint(args.src)['state_dict']
    result = LoFTR(config=deepcopy(full_default_cfg)).load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f'keys do not match the model: missing {result.missing_keys}, '
                           f'unexpected {result.unexpected_keys}')
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': state}, args.dst)
    reloaded = torch.load(args.dst, map_location='cpu', weights_only=True)['state_dict']
    assert reloaded.keys() == state.keys() and all(torch.equal(reloaded[k], state[k]) for k in state)
    print(f'{len(state)} tensors, no missing or unexpected keys; saved {args.dst}')


if __name__ == '__main__':
    main()
