"""Docker orchestration shared by prepare_dataset.sh and visualize.sh.

All commands run on the host; the Python work happens inside the SemVecNet images:
  stage 1         semvecnet-mcap-hrnet:phase1   helpers/mcap_mapping.py
  offset / export naruarjun/semvecnet:v2        helpers/dataset.py
  infer / eval    naruarjun/semvecnet:v2        helpers/run_model.py
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from common import (DEFAULT_CKPT, GPU_CHECK, HRNET_BASE, HRNET_IMAGE, OSM, REPO, SVN_IMAGE,
                    docker_base, docker_user, fetch_weight, mcap_seconds, pull_image, progress, require_osm)

BANNER = re.compile(
    '^(=+|NVIDIA Release|NVIDIA Deep Learning|PyTorch Version|Container image|Copyright|All rights|'
    'Various files|This container|By pulling|https://|NOTE: |   insufficient|   docker run|'
    '   Use the NVIDIA|WARNING: The NVIDIA|No CUDA runtime)')


def _echo(cmd):
    print('>> ' + ' '.join(shlex.quote(str(c)) for c in cmd), flush=True)


def _run(cmd, quiet=False):
    _echo(cmd)
    if not quiet:
        return subprocess.run([str(c) for c in cmd]).returncode
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if not BANNER.match(line):
            print(line, end='', flush=True)
    return proc.wait()


def _check(cmd, quiet=False):
    rc = _run(cmd, quiet)
    if rc:
        sys.exit(f'command failed (exit {rc}): {" ".join(str(c) for c in cmd[:8])} ...')


# --------------------------------------------------------------------------- images / assets
def prepare_stage1_assets(assets, engine, gpus='all'):
    """Build the HRNet TensorRT engine (once per GPU model) and the stage-1 image if missing."""
    assets, engine = Path(assets), Path(engine)
    assets.mkdir(parents=True, exist_ok=True)
    if not engine.is_file():
        print(f'>> One-time: building the HRNet TensorRT engine for this GPU (~15 min) -> {engine}', flush=True)
        w = assets / 'seg_weights'
        fetch_weight('seg_weights/mapillary_ocrnet.HRNet_Mscale_fast-rattlesnake.pth',
                     w / 'mapillary_ocrnet.HRNet_Mscale_fast-rattlesnake.pth')
        fetch_weight('seg_weights/hrnetv2_w48_imagenet_pretrained.pth', w / 'hrnetv2_w48_imagenet_pretrained.pth')
        cfg = assets / 'data/Mapillary/data/config.json'
        if not cfg.is_file():
            cfg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / 'semantic_mapping/config/config_65.json', cfg)
        trt = assets / 'TensorRT-tutorial'
        if not trt.is_dir():
            _check(['git', 'clone', '--depth', '1', 'https://github.com/naruarjun/TensorRT-tutorial.git', trt])
        (trt / 'build').mkdir(parents=True, exist_ok=True)
        script = r'''
        set -e
        python -c "import sys, runpy, torch; torch.set_grad_enabled(False); sys.argv=['convert-onnx.py']+sys.argv[1:]; runpy.run_path('convert-onnx.py', run_name='__main__')" \
            --dataset mapillary --cv 0 --bs_val 1 --eval folder --eval_folder ./imgs/test_imgs --dump_assets --dump_all_images \
            --n_scales 0.5,1.0 --snapshot ASSETS_PATH/seg_weights/mapillary_ocrnet.HRNet_Mscale_fast-rattlesnake.pth \
            --arch ocrnet.HRNet_Mscale --result_dir logs/onnx-export/mcap > build/convert.log 2>&1 || { tail -20 build/convert.log; exit 1; }
        trtexec --onnx=hrnet.onnx --fp16 --workspace=4096 --buildOnly --saveEngine=build/hrnet.engine > build/trtexec.log 2>&1 \
            || { tail -20 build/trtexec.log; exit 1; }
        '''
        _check([*docker_base(gpus), '-v', f'{assets}:/home/dcg-adlr-atao-data.cosmos277/assets',
                '-v', f'{trt}:/trt', '-w', '/trt', HRNET_BASE, 'bash', '-c', script], quiet=True)
        engine.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(trt / 'build/hrnet.engine'), engine)
    if subprocess.run(['docker', 'image', 'inspect', HRNET_IMAGE], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode:
        print(f'>> One-time: building {HRNET_IMAGE}', flush=True)
        _check(['docker', 'build', '-q', '-t', HRNET_IMAGE, '-f', REPO / 'docker/mcap_hrnet.Dockerfile', REPO / 'docker'])


def prepare_semvecnet(gpus='all'):
    pull_image(SVN_IMAGE)
    r = subprocess.run([*docker_base(gpus), SVN_IMAGE, 'python', '-c', GPU_CHECK],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    r = r.strip().splitlines()[-1] if r.strip() else ''
    print(f'  SemVecNet image GPU check: {r or "no output"}', flush=True)
    if not r.startswith('OK'):
        sys.exit('PyTorch cannot use the GPU in the SemVecNet image (see the line above)')


def ensure_checkpoint(path=None):
    ckpt = Path(path or os.environ.get('SEMVECNET_CKPT') or DEFAULT_CKPT).expanduser()
    if not ckpt.is_file():
        fetch_weight('SemVecNet checkpoints/nuscenes-semantic/mAP_epoch_99.pth', ckpt)
    return ckpt


# --------------------------------------------------------------------------- stage 1
def stage1(bag, out, camset='pano8', extra=None, osm=OSM, gpus='all', engine=None,
           hrnet_image=HRNET_IMAGE, live=False):
    """Semantic BEV maps for one bag (or split) into `out`."""
    out, engine, bag = Path(out), Path(engine), Path(bag)
    extra = ['--hz' if a == '--map-hz' else a for a in (extra or [])]
    if camset:
        extra = ['--cameras', camset, *extra]
    bag_dir = bag if bag.is_dir() else bag.parent
    bag_arg = '/bag' if bag.is_dir() else f'/bag/{bag.name}'
    out.mkdir(parents=True, exist_ok=True)
    cmd = [*docker_base(gpus), '-v', f'{REPO}:/repo:ro', '-v', f'{bag_dir}:/bag:ro',
           '-v', f'{engine}:/assets/hrnet.engine:ro', '-v', f'{out}:/out']
    s1 = ['--bag', bag_arg, '--out', '/out', '--engine', '/assets/hrnet.engine']
    if '--near-map' in extra and osm and str(osm) != 'none':
        require_osm(osm)
        cmd += ['-v', f'{Path(osm).resolve()}:/gt/map.osm:ro']
        filled = []
        for a in extra:
            filled.append(a)
            if a == '--near-map':
                filled.append('/gt/map.osm')
        extra = filled
    elif '--near-map' in extra:
        extra = [a for a in extra if a != '--near-map']
    cmd += [hrnet_image, 'python', '/repo/fine-tuning/helpers/mcap_mapping.py', *s1, *extra]
    if not live:
        return _run(cmd, quiet=True)
    duration = mcap_seconds(bag) if bag.is_file() else None
    with (out / 'stage1.log').open('w') as log, subprocess.Popen(
            [str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if line.startswith('  scan t+') and duration:
                elapsed = float(line.removeprefix('  scan t+').strip().removesuffix('s'))
                progress('Scanning MCAP', min(0.99, elapsed / duration), f'{elapsed:.0f}/{duration:.0f} s')
            else:
                print(line, end='', flush=True)
        return proc.wait()


# --------------------------------------------------------------------------- dataset tools
def estimate_offset(run, osm=OSM, gpus='all'):
    require_osm(osm)
    cmd = [*docker_base(gpus), '-v', f'{REPO}:/repo:ro', '-v', f'{Path(run).resolve()}:/run',
           '-v', f'{Path(osm).resolve()}:/gt/map.osm:ro', SVN_IMAGE,
           'python', '/repo/fine-tuning/helpers/dataset.py', 'offset',
           '--run', '/run', '--osm', '/gt/map.osm']
    return _run(cmd, quiet=True)


def export_dataset(runs, out, osm=OSM, gpus='all', extra=None):
    require_osm(osm)
    Path(out).mkdir(parents=True, exist_ok=True)
    cmd = [*docker_base(gpus), '-v', f'{REPO}:/repo:ro', '-v', f'{Path(runs).resolve()}:/runs:ro',
           '-v', f'{Path(osm).resolve()}:/gt/map.osm:ro', '-v', f'{Path(out).resolve()}:/dataset',
           SVN_IMAGE, 'python', '/repo/fine-tuning/helpers/dataset.py', 'build',
           '--runs', '/runs', '--osm', '/gt/map.osm', '--out', '/dataset', *(extra or [])]
    return _run(cmd, quiet=True)


# --------------------------------------------------------------------------- model tools
def model(command, run, gpus='all', checkpoint=None, osm=None, extra=None):
    """Run one helpers/run_model.py subcommand on a stage-1 run."""
    a = [str(x) for x in (extra or [])]
    mounts = ['-v', f'{REPO}:/repo:ro', '-v', f'{Path(run).resolve()}:/out']
    sub = [command, '--run', '/out', *a]
    if checkpoint:
        mounts += ['-v', f'{Path(checkpoint).resolve()}:/weights.pth:ro']
        sub += ['--checkpoint', '/weights.pth']
    if osm and str(osm) != 'none':
        require_osm(osm)
        mounts += ['-v', f'{Path(osm).resolve()}:/gt/map.osm:ro']
        sub += ['--osm', '/gt/map.osm']
    cmd = [*docker_base(gpus), *mounts, SVN_IMAGE, 'python', '/repo/fine-tuning/helpers/run_model.py', *sub]
    return _run(cmd, quiet=True)


def compare_weights(old, new, out, gpus='all'):
    Path(out).mkdir(parents=True, exist_ok=True)
    cmd = [*docker_base(gpus), '-v', f'{Path(old).resolve()}:/old:ro', '-v', f'{Path(new).resolve()}:/new:ro',
           '-v', f'{Path(out).resolve()}:/cmp', SVN_IMAGE, 'python', '/repo/fine-tuning/helpers/run_model.py',
           'weights', '--old', '/old', '--new', '/new', '--out', '/cmp']
    return _run(cmd, quiet=True)


def dataset_preview(data, split='both', out=None, gpus='all'):
    data = Path(data)
    out = Path(out) if out else data / 'visualization'
    out.mkdir(parents=True, exist_ok=True)
    cmd = ['docker', 'run', '--rm', *docker_user(), '-e', 'HOME=/tmp', '-e', 'PYTHONDONTWRITEBYTECODE=1',
           '-v', f'{REPO}:/repo:ro', '-v', f'{data.resolve()}:/data:ro',
           '-v', f'{out.resolve()}:/viz', SVN_IMAGE, 'python', '/repo/fine-tuning/helpers/run_model.py',
           'dataset', '--data', '/data', '--split', split, '--out', '/viz']
    return _run(cmd, quiet=True)
