"""Real-GPU text / one-image / two-image transport probe, separate from experiment samples."""
import base64
import json
from pathlib import Path
import time

from experiment import config, save
from gateway import Pool
from launch import parser, validate


def main():
    p = parser()
    p.set_defaults(version='v20')
    p.add_argument('--image', required=True)
    p.add_argument('--image2', required=True, help='A different evidence image for the multi-image check')
    args = p.parse_args()
    arms = validate(args)
    if len(arms) != 1:
        raise ValueError('Probe one version at a time')
    arm = arms[0]
    cfg = config(dict(vars(args), arm=arm))['local_provider']
    images = []
    for filename in (args.image, args.image2):
        encoded = base64.b64encode(Path(filename).read_bytes()).decode('ascii')
        images.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded}})
    folder = Path(args.output_root) / '_probes' / str(time.time_ns())
    pool = Pool(getattr(args, arm + '_gpus'), cfg, folder)
    try:
        results = []
        for count in (0, 1, 2):
            text = ('Return the JSON object {"ready":true}.' if count == 0 else
                    f'Describe each of the {count} attached image(s) separately, in input order. Return JSON with an images list.')
            body = dict(model='TabFlash-4B', max_tokens=512, messages=[
                dict(role='system', content='Follow the request accurately.'),
                dict(role='user', content=images[:count] + [dict(type='text', text=text)])])
            result = pool.call(body)
            if not result['choices'][0]['message']['content'].strip():
                raise ValueError(f'Empty output for image_count={count}')
            results.append(result)
            save(folder / 'responses.json', results)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        print(f'Probe completed: {folder}; manually check multi-image descriptions against image order.', flush=True)
    finally:
        pool.close()


if __name__ == '__main__':
    main()
