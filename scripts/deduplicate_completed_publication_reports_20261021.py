#!/usr/bin/env python3
"""Apply a SHA-verified, byte-preserving hardlink plan for immutable report copies."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/itm_rework/protocol/publication_report_storage_dedup_20261021_v1'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(8*1024**2),b''):h.update(data)
    return h.hexdigest()


def main():
    if (OUT/'receipt.json').exists() or (OUT/'journal.jsonl').exists():raise FileExistsError('No automatic repeat of deduplication')
    plan=json.loads((OUT/'plan.json').read_text());assert plan['status']=='dry_run_complete'
    before=shutil.disk_usage(ROOT).free;completed=0;reclaimed=0;start=time.monotonic()
    cache={}
    with (OUT/'journal.jsonl').open('x') as journal:
        def log(value):
            journal.write(json.dumps(value,ensure_ascii=False)+'\n');journal.flush();os.fsync(journal.fileno())
        for item in plan['operations']:
            if time.monotonic()-start>1800:raise TimeoutError('Bounded report deduplication')
            canonical,target=map(Path,[item['canonical'],item['target']])
            assert canonical.is_relative_to(ROOT/'outputs/itm_rework/method') or canonical.is_relative_to(ROOT/'outputs/itm_rework/analysis')
            assert target.is_relative_to(ROOT/'outputs/itm_rework/method') or target.is_relative_to(ROOT/'outputs/itm_rework/analysis')
            assert canonical.suffix==target.suffix=='.json' and not canonical.is_symlink() and not target.is_symlink()
            assert canonical.resolve()==canonical and target.resolve()==target
            a,b=canonical.stat(),target.stat();old=item['original']
            assert (b.st_dev,b.st_ino,b.st_size,b.st_nlink)==(old['device'],old['inode'],item['bytes'],1)
            assert (a.st_dev,a.st_uid,a.st_gid,a.st_mode)==(b.st_dev,b.st_uid,b.st_gid,b.st_mode)
            identity=(str(canonical),a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns)
            if identity not in cache:cache[identity]=sha(canonical)
            assert cache[identity]==sha(target)==item['sha256']
            backup=target.with_name(target.name+'.dedup-original-20261021')
            temporary=target.with_name(target.name+'.dedup-link-20261021')
            assert not backup.exists() and not temporary.exists()
            log(dict(status='verified_before',**item))
            os.link(target,backup)
            try:
                os.link(canonical,temporary);os.replace(temporary,target)
                assert sha(target)==item['sha256']
                assert (target.stat().st_dev,target.stat().st_ino)==(canonical.stat().st_dev,canonical.stat().st_ino)
                backup.unlink()
            except BaseException:
                os.replace(backup,target)
                temporary.unlink(missing_ok=True)
                log(dict(status='rolled_back',target=str(target)));raise
            completed+=1;reclaimed+=item['reclaim_allocated_bytes']
            log(dict(status='verified_after',target=str(target),canonical=str(canonical),sha256=item['sha256']))
    receipt=dict(status='passed',completed=completed,content_and_paths_preserved=True,
        reclaimed_allocated_bytes=reclaimed,free_bytes_before=before,free_bytes_after=shutil.disk_usage(ROOT).free,
        plan_sha256=sha(OUT/'plan.json'),journal_sha256=sha(OUT/'journal.jsonl'),script_sha256=sha(Path(__file__)),
        scope=plan['scope'],elapsed_seconds=time.monotonic()-start,
        recovery='Copies can be separated again from the surviving identical bytes; original metadata is recorded in plan and journal.',
        weights_or_predictions_deleted=0,source_or_cache_modifications=0)
    (OUT/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(receipt,flush=True)


if __name__=='__main__':main()
