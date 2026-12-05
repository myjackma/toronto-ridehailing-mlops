"""Discover the official CSV from CKAN, not a hard-coded resource UUID."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from src.core import daily, dump, sha

PACKAGE = 'private-transportation-companies-summary-and-trip-data'
API = 'https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show?id=' + PACKAGE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='data/summary_stats.csv')
    args = p.parse_args()
    with urlopen(API, timeout=45) as response:
        result = json.load(response)['result']
    candidates = [r for r in result['resources'] if 'summary_stats' in r['name'].lower() and r['format'].lower() == 'csv']
    if len(candidates) != 1:
        raise SystemExit(f'Expected one summary_stats CSV, got {len(candidates)}. Download manually from portal.')
    resource = candidates[0]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with urlopen(resource['url'], timeout=90) as response:
        tmp.write_bytes(response.read())
    daily(tmp)
    tmp.replace(path)
    dump(path.with_suffix('.source.json'), {'source': resource['url'], 'resource_id': resource['id'], 'sha256': sha(path), 'license': result.get('license_title'), 'kind': 'official'})
    print(f'Saved {path} ({sha(path)[:12]})')


if __name__ == '__main__':
    main()
