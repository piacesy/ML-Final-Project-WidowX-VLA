"""Recover and verify the exact P4/F4 ordering without any underlying images."""
import csv
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent/'evidence/main'


def check_starts(local_file=None):
    archive = json.loads((DATA/'P4_F4_archive.json').read_text())
    with (DATA/'bridge_starts.csv').open(newline='',encoding='ascii') as stream:
        rows = list(csv.DictReader(stream))
    starts = [(int(r['shard']), int(r['trajectory']), int(r['timestep'])) for r in rows]
    assert len(set(starts)) == len(starts) == archive['samples'] == 128000
    assert all(0 <= i < 1024 and j >= 0 and t >= 0 for i,j,t in starts)
    source = [dict(episode_id=f'bridge_dataset-train.tfrecord-{i:05d}-of-01024__{j}',timestep=t)
              for i,j,t in starts]
    raw = (json.dumps(source, indent=2)+'\n').encode()
    assert hashlib.sha256(raw).hexdigest() == archive['indices_sha256']
    if local_file is not None:
        assert local_file.read_bytes() == raw, 'Local frame selection differs from the archived run'
    with (DATA/'P4_F4_labels.csv').open(newline='',encoding='ascii') as stream:
        stats = list(csv.DictReader(stream))
    i = 0
    for row in stats:
        n = int(row['samples'])
        assert sum(t == 0 for _,_,t in starts[i:i+n]) == int(row['first'])
        i += n
    assert i == len(starts) and sum(t==0 for _,_,t in starts) == 3665
    return source


if __name__ == '__main__':
    print('Verified', len(check_starts()), 'Bridge starts and 3,665 masked first frames.')
