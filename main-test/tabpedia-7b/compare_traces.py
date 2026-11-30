"""Fail unless official and wrapped generation inputs/config/output tokens agree."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', type=Path,
                    default=Path(__file__).resolve().parent / 'outputs/official_compare_v3')
    args = ap.parse_args()
    official = json.loads((args.directory / 'official_trace.json').read_text())
    adapter = json.loads((args.directory / 'adapter_trace.json').read_text())
    if not official or len(official) != len(adapter):
        raise ValueError('Missing traces or different sample counts')
    keys = ('input_ids', 'attention_mask', 'high_res_image', 'low_res_image',
            'input_token_ids', 'generation', 'output_token_ids')
    for i, (a, b) in enumerate(zip(official, adapter)):
        for key in keys:
            if key not in a or key not in b or a[key] != b[key]:
                raise ValueError(f'Sample {i}: mismatch in {key}')
    print(f'PASS: all {len(official)} samples match inputs, generation config and output tokens')


if __name__ == '__main__':
    main()
