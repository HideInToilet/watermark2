"""Extract the selected, already-published first-turn replacement pairs."""
import hashlib
import io
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from PIL import Image

REVISION = '6c254560879df7851233ea0fd2ae2a62764d0ef2'
# Rows in the authors' test_metadata/edit_turns.json, chosen by instruction alone.
ROWS = (36,45,52,55,59,76,86,89,101,102,107,119,125,134,139,171,199,206,230,
        232,248,259,262,265,273,290,303,309,320,333,361,382,388,390,404,407,408,
        441,444,459,464,477,480,494,502,509,522,542,550,553,565,571,580,597,622,
        636,646,662,677,690,697,713,719,727,733,741,747,753,769,779,788,790,796,
        799,818,822,828,843,849,857,858,892,907,919,931,938,954,956,960,971,979,
        993,1009,1025)
SHARDS = [
    '4577b86a01317a20f11131a8c0367df868bcae88d95ed65281aa0054afeda556',
    'cf933c752394100e66b98a11bd74658c262f7b1efad6caa19bfc66217abb9b38',
    'bd5ac8d1bbd3d6a36853d063040c63b2b476e4a4b6dd4a9f0b04dd6dce60e99a',
    'f34c21b85d842ae6b3f5fbe83b06fcfb1165423528b86c3999ff2ce25458c4c4',
    'd7183c4dfdb28108f6896e342b3da8405f1867d6eae3ce45df6e4edbd88a17ad',
    '43dd716ac10c5884e8a301457ff86a62180d77d76427b26fdd6b55815730aeb1']


def prepare(raw, dst):
    turns=json.loads((raw/'turns.json').read_bytes())
    wanted={turns[i]['input'].split('-')[0]:(i,turns[i]['instruction']) for i in ROWS}
    assert len(wanted)==len(ROWS) and all(turns[i]['input'].endswith('-input.png') for i in ROWS)
    dst.mkdir(exist_ok=True,parents=True)
    records=[]
    for n,expected in enumerate(SHARDS):
        path=raw/f'test-{n:05d}-of-00006.parquet'
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==expected
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            for row in batch.to_pylist():
                scene=str(row['img_id'])
                if scene not in wanted or int(row['turn_index'])!=1:
                    continue
                idx,instruction=wanted[scene]
                assert row['instruction'].strip()==instruction.strip()
                hashes={}
                for field in ('source_img','target_img','mask_img'):
                    data=row[field]['bytes']
                    (dst/f'{idx}_{field}.img').write_bytes(data)
                    hashes[field]=hashlib.sha256(data).hexdigest()
                with Image.open(io.BytesIO(row['mask_img']['bytes'])) as mask:
                    assert mask.mode=='RGBA'
                    h=mask.getchannel('A').histogram()
                    area=sum(h[:128])/sum(h)
                records.append(dict(id=idx,scene=scene,instruction=instruction,area=area,sha256=hashes))
    assert {r['id'] for r in records}==set(ROWS) and len(records)==len(ROWS)
    for r in records:
        a=r['area']
        r['stratum']='lt1' if a<.01 else '1to10' if a<=.10 else 'gt10'
    for st in ('lt1','1to10','gt10'):
        members=sorted((r for r in records if r['stratum']==st),
                       key=lambda r:hashlib.sha256(('sosa4/'+r['scene']).encode()).digest())
        for j,r in enumerate(members):
            r['split']='pilot' if j%3==0 else 'test'
    (dst/'manifest.json').write_bytes(json.dumps(sorted(records,key=lambda r:r['id']),indent=2).encode())


if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
