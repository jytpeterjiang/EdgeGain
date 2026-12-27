"""Verify pooled IoUs and report wall-interior diagnostics without a GPU."""
from pathlib import Path
import csv
import json
import math
import statistics
import sys


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def table(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def verify(root):
    config = read(root / 'config.json')
    assert not config['smoke'] and config['seeds'] == [42, 43]
    for seed in ('42', '43'):
        for key in ('ohem', 'mid', 'edge', 'semantic'):
            history = read(root / seed / (key + '_train.json'))
            assert [r['steps'] for r in history] == [706] * 4
            assert all(math.isfinite(r['loss']) for r in history)
    for split, n in [('dev', 150), ('val', 500)]:
        folder = root / split
        values = {(r['seed'], r['model']): r for r in table(folder / 'scores.csv')}
        assert len(values) == 21
        for seed in ('42', '43'):
            raw = read(folder / seed / 'counts.json')
            pixels = table(folder / seed / 'pixels.csv')
            assert len(pixels) == n * 7 and len(raw) == 7
            for model, counts in raw.items():
                items = [r for r in pixels if r['model'] == model]
                assert [r['image'] for r in items] == config['images'][split]
                assert len(counts) == n
                for index, (r, a) in enumerate(zip(items, counts)):
                    assert len(a) == 83
                    assert a[-2:] == [int(r['wrong']), int(r['inner'])]
                    assert a[-2] == raw['edge'][index][-2] + int(r['lost_vs_edge']) - int(r['fixed_vs_edge'])
                sums = [sum(t) for t in zip(*counts)]
                for start, size, metric in [(5, 19, 'full'), (43, 19, 'boundary'),
                                            (48, 3, 'thin_boundary'), (8, 1, 'wall'),
                                            (9, 1, 'fence'), (20, 1, 'bus')]:
                    ratios = [sums[i] / sums[i+19] for i in range(start, start+size) if sums[i+19]]
                    assert abs(100 * statistics.mean(ratios) - float(values[seed, model][metric])) < 1e-8
                assert abs(100 * sums[81] / sums[82] - float(values[seed, model]['inner_error'])) < 1e-8

            def total(field, model='edge'):
                return sum(int(r[field]) for r in pixels if r['model'] == model)

            damaged = total('damaged_vs_official')
            def fraction(field, model='edge'):
                return round(100 * total(field, model) / damaged, 4) if damaged else 'NA'

            print(split, seed, 'new errors', damaged, 'majority %', fraction('new_error_local_wall_majority'),
                  'protected %', fraction('new_error_protected'), 'recovered %',
                  fraction('new_error_recovered', 'protected'), 'coverage %',
                  round(100 * total('protected_pixels') / total('pixels'), 4))
            for k in ['mean', 'protected']:
                print(k, 'fixed', total('fixed_vs_edge', k), 'lost', total('lost_vs_edge', k),
                      'new errors recovered', total('new_error_recovered', k))
        for row in table(folder / 'paired.csv'):
            field = row['metric']
            differences = [float(values[s, row['model']][field]) - float(values[s, row['reference']][field])
                           for s in ('42', '43')]
            assert abs(statistics.mean(differences) - float(row['delta_pp'])) < 1e-8
    print('Verified')


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
