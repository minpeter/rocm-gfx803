"""Pull a public OCI image from GHCR and unpack it into a rootfs without docker (layer order, OCI whiteouts).
Each blob downloads as parallel 64 MB HTTP ranges (GHCR throttles single connections), resumes after dropped
connections and is sha256-verified. Copy of blender-gfx803/scripts/oci_pull.py with segmented downloads.
Usage: python3 oci_pull.py <repo> <tag> <rootfs dir>
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

repo, tag, root = sys.argv[1:4]
SEG_WORKERS = int(os.environ.get("OCI_SEGMENT_WORKERS", "16"))
ACC = ("application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,"
       "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json")


def get(path, accept=ACC, start=0):
    # GHCR anonymous tokens expire within minutes and a 9 GB layer takes longer: fresh token per request.
    tok = json.load(urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{repo}:pull"))["token"]
    h = {"Authorization": f"Bearer {tok}", "Accept": accept}
    if start:
        h["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(f"https://ghcr.io/v2/{repo}/{path}", headers=h), timeout=60)


SEGMENT = 64 << 20  # GHCR throttles each connection (~1 MB/s here): big blobs download as parallel ranges


def fetch_range(dg, path, start, end):
    """Download bytes [start, end) of blob dg into path (resumable)."""
    for attempt in range(80):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= end - start:
            return
        try:
            tok = json.load(urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{repo}:pull"))["token"]
            h = {"Authorization": f"Bearer {tok}", "Range": f"bytes={start + have}-{end - 1}"}
            req = urllib.request.Request(f"https://ghcr.io/v2/{repo}/blobs/{dg}", headers=h)
            with urllib.request.urlopen(req, timeout=60) as r, open(path, 'ab') as f:
                if r.status != 206:
                    raise IOError(f'no range support ({r.status})')
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception as e:  # noqa: BLE001 - dropped connections, timeouts: resume
            time.sleep(min(30, 2 ** min(attempt, 5)))
    raise SystemExit(f'gave up on {dg} [{start}, {end})')


def fetch(layer, cache):
    dg, size = layer["digest"], layer["size"]
    blob = os.path.join(cache, dg.replace(':', '_'))
    if os.path.exists(blob):
        return blob
    seg_dir = blob + '.segs'
    os.makedirs(seg_dir, exist_ok=True)
    bounds = [(s, min(s + SEGMENT, size)) for s in range(0, size, SEGMENT)]
    with ThreadPoolExecutor(SEG_WORKERS) as pool:
        list(pool.map(lambda b: fetch_range(dg, os.path.join(seg_dir, f'{b[0]:016d}'), *b), bounds))
    h = hashlib.sha256()
    with open(blob + '.part', 'wb') as out:
        for s, _ in bounds:
            with open(os.path.join(seg_dir, f'{s:016d}'), 'rb') as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
                    out.write(chunk)
    if 'sha256:' + h.hexdigest() != dg:
        shutil.rmtree(seg_dir)
        os.remove(blob + '.part')
        raise SystemExit(f'digest mismatch on {dg}, segments removed: run again')
    os.rename(blob + '.part', blob)
    shutil.rmtree(seg_dir)
    print(f'downloaded {dg[:19]} {size / 1e9:.2f} GB', flush=True)
    return blob


m = json.load(get(f"manifests/{tag}"))
if "manifests" in m:
    d = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")["digest"]
    m = json.load(get(f"manifests/{d}"))
os.makedirs(root, exist_ok=True)
cache = root.rstrip('/') + '.layers'
os.makedirs(cache, exist_ok=True)
blobs = [fetch(l, cache) for l in sorted(m["layers"], key=lambda l: -l["size"])]
by_digest = {os.path.basename(b): b for b in blobs}
for i, layer in enumerate(m["layers"]):
    blob = by_digest[layer["digest"].replace(':', '_')]
    comp = '--zstd' if 'zstd' in layer["mediaType"] else '-z'
    names = subprocess.run(['tar', comp, '-tf', blob], capture_output=True, text=True, check=True).stdout.split('\n')
    for n in names:  # whiteouts delete paths from lower layers
        base = os.path.basename(n.rstrip('/'))
        if base == '.wh..wh..opq':
            d = os.path.join(root, os.path.dirname(n))
            if os.path.isdir(d):
                for e in os.listdir(d):
                    p = os.path.join(d, e)
                    shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        elif base.startswith('.wh.'):
            p = os.path.join(root, os.path.dirname(n), base[4:])
            if os.path.lexists(p):
                shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
    subprocess.run(['tar', comp, '-xf', blob, '-C', root, '--exclude=*/.wh.*', '--exclude=.wh.*',
                    '--no-same-owner', '--delay-directory-restore'], check=True)
    print(f'layer {i + 1}/{len(m["layers"])} {layer["size"] / 1e9:.2f} GB extracted', flush=True)
print('rootfs ready:', root)