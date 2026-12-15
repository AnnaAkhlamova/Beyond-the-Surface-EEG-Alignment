#!/usr/bin/env python
"""Download THINGS-EEG2 from OSF and lay it out the way this repository expects.

Source (Gifford et al., 2022, CC-BY 4.0): https://osf.io/3jk45/
  - preprocessed EEG  : OSF component anp5v   (sub-XX.zip = 17 channels, sub-XX__63_channels.zip = 63 + stim)
  - image set         : OSF component y63gw   (training_images.zip, test_images.zip, image_metadata.npy)

Result (the same layout as the team's Hugging Face copy):
  <root>/eeg/17ch/sub-01/preprocessed_eeg_{training,test}.npy
  <root>/eeg/63ch/sub-01/preprocessed_eeg_{training,test}.npy      (only with --channels 63 or both)
  <root>/images/{training_images.zip,test_images.zip,image_metadata.npy}

Use it without Hugging Face:
  python scripts/download_osf.py --root /data/things_eeg2
  import eeg_data
  eeg_data.configure(local_root='/data/things_eeg2', config_dir='preproc_out')

Disk: 17 channels = about 1.1 GB per subject (about 11 GB for all 10); 63 channels = about 4.2 GB per subject
(about 42 GB for all 10); images = 0.7 GB. During a download one extra zip of the same size is on disk; it is deleted
right after its two .npy files are extracted.
Re-running skips what is already there, so a broken run can simply be started again.

Only the Python standard library is used. The .npy files are pickled dicts (see eeg_data/common.py: a restricted
unpickler is used when they are loaded). They are unchanged copies of the official OSF files.
"""
import argparse
import os
import shutil
import sys
import urllib.request
import zipfile

# OSF download ids (https://osf.io/download/<id>/), read from the OSF API of components anp5v and y63gw
EEG17 = {'sub-01': 'nb8wr', 'sub-02': 'u43p5', 'sub-03': 'fy4n6', 'sub-04': 'py8jz', 'sub-05': '2cn7v',
         'sub-06': 'bd83f', 'sub-07': 'mw8hr', 'sub-08': 'n9bzm', 'sub-09': 'fv6jz', 'sub-10': '8fyu9'}
EEG63 = {'sub-01': '7gxvj', 'sub-02': 'ycfq3', 'sub-03': 'eqjbv', 'sub-04': 'y3ghr', 'sub-05': '2we8r',
         'sub-06': '3c7hm', 'sub-07': 'k3xm7', 'sub-08': 'hr3p5', 'sub-09': 'jgh8q', 'sub-10': 'd6pmy'}
IMAGES = {'training_images.zip': '3v527', 'test_images.zip': 'znu7b', 'image_metadata.npy': 'qkgtf'}
FILES = ('preprocessed_eeg_training.npy', 'preprocessed_eeg_test.npy')


def download(osf_id, dest):
    """Stream https://osf.io/download/<id>/ to dest (through a .part file)."""
    part = dest + '.part'
    req = urllib.request.Request(f'https://osf.io/download/{osf_id}/', headers={'User-Agent': 'things-eeg2-downloader'})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        done = 0
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
            done += len(b)
            if total:
                print(f'\r    {done / 1e9:.2f} / {total / 1e9:.2f} GB', end='', flush=True)
        print()
    if total and done != total:
        raise IOError(f'incomplete download: {done} of {total} bytes')
    os.replace(part, dest)


def get_eeg(root, ch, sub, osf_id):
    out_dir = os.path.join(root, 'eeg', ch, sub)
    wanted = [os.path.join(out_dir, f) for f in FILES]
    if all(os.path.exists(p) for p in wanted):
        print(f'  {ch}/{sub}: already there')
        return
    os.makedirs(out_dir, exist_ok=True)
    zpath = os.path.join(root, f'_{ch}_{sub}.zip')
    print(f'  {ch}/{sub}: downloading')
    download(osf_id, zpath)
    with zipfile.ZipFile(zpath) as z:
        for f in FILES:
            members = [m for m in z.namelist() if m.endswith('/' + f) or m == f]
            if len(members) != 1:
                raise RuntimeError(f'{f} not found in the archive of {sub}: {z.namelist()}')
            with z.open(members[0]) as src, open(os.path.join(out_dir, f) + '.part', 'wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            os.replace(os.path.join(out_dir, f) + '.part', os.path.join(out_dir, f))
    os.remove(zpath)


def get_images(root):
    d = os.path.join(root, 'images')
    os.makedirs(d, exist_ok=True)
    for name, osf_id in IMAGES.items():
        p = os.path.join(d, name)
        if os.path.exists(p):
            print(f'  images/{name}: already there')
            continue
        print(f'  images/{name}: downloading')
        download(osf_id, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='target folder (created if missing)')
    ap.add_argument('--channels', choices=['17', '63', 'both'], default='17', help='which EEG version (default 17)')
    ap.add_argument('--subjects', nargs='*', default=sorted(EEG17), help='e.g. sub-01 sub-08 (default: all 10)')
    ap.add_argument('--no-images', action='store_true', help='skip the image set')
    a = ap.parse_args()
    bad = [s for s in a.subjects if s not in EEG17]
    if bad:
        sys.exit(f'unknown subjects: {bad}')
    os.makedirs(a.root, exist_ok=True)
    if a.channels in ('17', 'both'):
        for s in a.subjects:
            get_eeg(a.root, '17ch', s, EEG17[s])
    if a.channels in ('63', 'both'):
        for s in a.subjects:
            get_eeg(a.root, '63ch', s, EEG63[s])
    if not a.no_images:
        get_images(a.root)
    print('done. Use: eeg_data.configure(local_root=%r, config_dir="preproc_out")' % a.root)


if __name__ == '__main__':
    main()
