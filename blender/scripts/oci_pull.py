"""Pull a public OCI image from GHCR and unpack it into a rootfs without docker (layer order, OCI whiteouts).
Blobs download concurrently, resume after dropped connections (HTTP Range) and are sha256-verified.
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
ACC = ("application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,"
       "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json")


def get(path, accept=ACC, start=0):
    # GHCR anonymous tokens expire within minutes and a 9 GB layer takes longer: fresh token per request.
    tok = json.load(urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{repo}:pull"))["token"]
    h = {"Authorization": f"Bearer {tok}", "Accept": accept}
    if start:
        h["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(f"https://ghcr.io/v2/{repo}/{path}", headers=h), timeout=60)


def fetch(layer, cache):
    dg, size = layer["digest"], layer["size"]
    blob = os.path.join(cache, dg.replace(':', '_'))
    part = blob + '.part'
    for attempt in range(50):
        if os.path.exists(blob):
            return blob
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            if have < size:
                with get(f"blobs/{dg}", "*/*", start=have) as r, open(part, 'ab' if have else 'wb') as f:
                    if have and r.status != 206:  # server ignored Range: start over
                        f.truncate(0)
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
            if os.path.getsize(part) != size:
                raise IOError(f'short read {os.path.getsize(part)}/{size}')
            h = hashlib.sha256()
            with open(part, 'rb') as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
            if 'sha256:' + h.hexdigest() != dg:
                os.remove(part)
                raise IOError('digest mismatch, restarting')
            os.rename(part, blob)
            print(f'downloaded {dg[:19]} {size / 1e9:.2f} GB', flush=True)
        except Exception as e:  # noqa: BLE001 - dropped connections, timeouts: resume
            print(f'retry {dg[:19]} after {e!r} at {have / 1e9:.2f} GB', flush=True)
            time.sleep(min(60, 2 ** attempt))
    raise SystemExit(f'gave up on {dg}')


m = json.load(get(f"manifests/{tag}"))
if "manifests" in m:
    d = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")["digest"]
    m = json.load(get(f"manifests/{d}"))
os.makedirs(root, exist_ok=True)
cache = root.rstrip('/') + '.layers'
os.makedirs(cache, exist_ok=True)
with ThreadPoolExecutor(4) as pool:
    blobs = list(pool.map(lambda l: fetch(l, cache), sorted(m["layers"], key=lambda l: -l["size"])))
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
