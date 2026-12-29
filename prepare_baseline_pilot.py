"""Create a reproducible, category-balanced FF++ c23 pilot index."""

import argparse
import json
import random
from pathlib import Path


CATEGORIES = ('FF-real', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT')
SPLITS = ('train', 'val', 'test')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int, default=1020)
    parser.add_argument('--fraction', type=float, default=0.1)
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error('--fraction must be in (0, 1].')

    source = json.loads(Path(args.source).read_text(encoding='utf-8'))
    original = source['FaceForensics++']
    selected = {'FaceForensics++': {category: {} for category in CATEGORIES}}
    manifest = {'seed': args.seed, 'fraction': args.fraction, 'compression': 'c23', 'splits': {}}

    for split_index, split in enumerate(SPLITS):
        fake_keys = set.intersection(*(
            set(original[category][split]['c23'])
            for category in CATEGORIES[1:]
        ))
        real_keys = set(original['FF-real'][split]['c23'])
        eligible = sorted(
            key for key in fake_keys if key.split('_')[0] in real_keys
        )
        # One manipulated video per source keeps every category equally represented.
        by_source = {}
        for key in eligible:
            by_source.setdefault(key.split('_')[0], key)
        sources = sorted(by_source)
        count = max(1, round(len(sources) * args.fraction))
        chosen_sources = sorted(random.Random(args.seed + split_index).sample(sources, count))
        chosen_fake_keys = [by_source[source_id] for source_id in chosen_sources]

        for category in CATEGORIES:
            keys = chosen_sources if category == 'FF-real' else chosen_fake_keys
            selected['FaceForensics++'][category][split] = {
                'c23': {key: original[category][split]['c23'][key] for key in keys}
            }
        manifest['splits'][split] = {
            'source_videos': chosen_sources,
            'manipulated_videos': chosen_fake_keys,
            'videos_per_category': count,
        }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'FaceForensics++.json').write_text(
        json.dumps(selected, indent=2), encoding='utf-8'
    )
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({
        split: info['videos_per_category'] for split, info in manifest['splits'].items()
    }))
    print(f'Index and manifest saved in {output}')


if __name__ == '__main__':
    main()
