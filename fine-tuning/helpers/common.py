"""Shared settings and helpers for the fine-tuning entry points.

Everything that more than one of fine-tuning/prepare_dataset.sh, train.sh and visualize.sh needs
lives here: repository paths, Docker images, camera presets, the curated bag plans, and the small
Docker / rclone / MCAP helpers. Standard library only, so it also runs on a login node.
"""
import json
import os
import os.path as osp
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / 'fine-tuning'
HELPERS = TOOLS / 'helpers'
OSM = TOOLS / 'ring_road.osm'
MAPS_URL = 'https://drive.google.com/drive/folders/19dYQiaLV9ZQ7KtriXxWlO38N4E2GCZSF'


def require_osm(path):
    """Fail before processing or mounting a missing Lanelet2 map."""
    path = Path(path).expanduser()
    if not path.is_file():
        sys.exit(f'Lanelet2 map not found: {path}\n'
                 f'Download ring_road.osm from maps/ring_road/lanelet in the Maps folder: {MAPS_URL}\n'
                 f'Place it at {OSM}, or pass the path to your map explicitly.')
    return path

# rclone credentials kept in the checkout (gitignored) take precedence over ~/.config/rclone
if (REPO / 'fine-tuning/rclone.conf').is_file():
    os.environ.setdefault('RCLONE_CONFIG', str(REPO / 'fine-tuning/rclone.conf'))

BAGS_FOLDER_ID = '127Kw3o7Org474rkK1wwMDRZKiYHaR0Db'   # Drive folder "Bags"
WEIGHTS_FOLDER_ID = '1bV7mnjSOYg2M-LBbM59C_eFDIvqvZZ7i'  # Drive folder with the model weights
SVN_IMAGE = 'naruarjun/semvecnet:v2'
HRNET_BASE = 'naruarjun/tensorrt-nvidia-semseg'
HRNET_IMAGE = 'semvecnet-mcap-hrnet:phase1'
DEFAULT_CKPT = REPO / 'SemVecNet/ckpts/mAP_epoch_99.pth'

PANO8 = ['camera_pano_nn', 'camera_pano_ne', 'camera_pano_ee', 'camera_pano_se',
         'camera_pano_ss', 'camera_pano_sw', 'camera_pano_ww', 'camera_pano_nw']
PANO8_CSV = ','.join(PANO8)
PRESETS = dict(pano8=PANO8, pano6=[c for c in PANO8 if c not in ('camera_pano_ee', 'camera_pano_ww')], all=None)

# Run inside the SemVecNet image: a real conv + backward, so an unsupported GPU fails up front.
GPU_CHECK = ('import torch; x = torch.ones(1, 3, 8, 8, device="cuda", requires_grad=True); torch.nn.Conv2d(3, 4, 3).cuda()(x).sum().backward(); '
             'print("OK", torch.cuda.get_device_name(0))')

OFFSET_VERSION = 3  # bump when the pose/map fit changes, so stale offset.json files are recomputed

# Defaults (all overridable through the environment by the shell scripts)
DEFAULT_WORK = Path.home() / 'semvecnet-phase1'
DEFAULT_RUNS = Path.home() / 'Desktop/data/semvecnet_runs'
DEFAULT_ASSETS = Path.home() / 'Desktop/data/semvecnet_assets'
DEFAULT_DATASET = REPO / 'data'
DEFAULT_FT_OUT = Path.home() / 'semvecnet-finetune'
DEFAULT_CMP_OUT = Path.home() / 'semvecnet-compare'


# --------------------------------------------------------------------------- bag plans
# Curated plans used by prepare_dataset.sh. They used to be separate text files; each line is
# "<split path inside the Drive Bags folder> <camera set> [extra stage-1 options]".
PLAN_ALL = """
# All usable Ring Road bags (GPS odom/INSPVA + 6 or 8 roof cameras), one split per line.
# Paths are relative to the Drive Bags folder. 6-camera bags use all cameras; 8-camera bags use pano8.
# Excluded: duplicate copies and re-exports (Copy of ..., *_with_bevfusion, *_debug).
Bags_Perception_Specific/pano_lidar_cc_20261114_133353/pano_lidar_cc_20261114_133353_0.mcap all --expect-cameras 6 --near-map  # day, snow possible, 12 GB
Bags_Perception_Specific/pano_lidar_cc_20261114_171252/pano_lidar_cc_20261114_171252_0.mcap all --expect-cameras 6 --near-map  # dusk, snow possible, 21 GB
Bags_Perception_Specific/pano_lidar_cc_20261114_171252/pano_lidar_cc_20261114_171252_1.mcap all --expect-cameras 6 --near-map  # dusk, snow possible, 18 GB
Bags_Perception_Specific/sensors_2026_07_07-22_57_05/sensors_2026_07_07-22_57_05_0.mcap pano8 --expect-cameras 8 --near-map  # day, snow snow_unknown, 1 GB
Bags_Perception_Specific/sensors_2026_07_07-23_01_24/sensors_2026_07_07-23_01_24_0.mcap pano8 --expect-cameras 8 --near-map  # day, snow snow_unknown, 21 GB
Bags_Perception_Specific/sensors_2026_07_07-23_01_24/sensors_2026_07_07-23_01_24_1.mcap pano8 --expect-cameras 8 --near-map  # day, snow snow_unknown, 21 GB
Bags_Perception_Specific/sensors_2026_07_07-23_01_24/sensors_2026_07_07-23_01_24_2.mcap pano8 --expect-cameras 8 --near-map  # day, snow snow_unknown, 21 GB
Bags_Perception_Specific/sensors_2026_07_07-23_01_24/sensors_2026_07_07-23_01_24_3.mcap pano8 --expect-cameras 8 --near-map  # day, snow snow_unknown, 21 GB
"""

PLAN_B = """
# Plan B: six training splits and two held-out test splits. Paths are relative to the shared Drive Bags folder.
# Use all available camera topics for the native six-camera recordings; do not downsample any eight-camera drive.
May_30_ring_road_rosbags/may_30_ring_road_test_2/may_30_ring_road_test_2_0.mcap all --expect-cameras 6 --map-hz 5 --near-map
May_30_ring_road_rosbags/may_30_ring_road_test_5/may_30_ring_road_test_5_1.mcap pano8 --expect-cameras 8 --map-hz 5 --near-map
recording_20260217_224728/recording_20260217_224728_0.mcap pano8 --expect-cameras 8 --map-hz 5 --near-map
eidos/recording_20260217_224728_1_with_eidos.mcap pano8 --expect-cameras 8 --map-hz 5 --near-map
Bags_Perception_Specific/pano_lidar_cc_20261029_190612/pano_lidar_cc_20261029_190612_1.mcap all --expect-cameras 6 --map-hz 5 --near-map
Bags_Perception_Specific/pano_lidar_cc_20261029_190612/pano_lidar_cc_20261029_190612_2.mcap all --expect-cameras 6 --map-hz 5 --near-map
recording_20260224_213947/recording_20260224_213947_0.mcap pano8 --expect-cameras 8 --map-hz 5 --near-map
recording_20260224_213947/recording_20260224_213947_1.mcap pano8 --expect-cameras 8 --map-hz 5 --near-map
"""

PLAN_SMOKE = """
# Smoke test: three bags covering 6-cam night, 6-cam day, and an 8-cam bag whose pose comes from INSPVA (no odom).
Bags_Perception_Specific/pano_lidar_cc_20261029_190147/pano_lidar_cc_20261029_190147_0.mcap all --expect-cameras 6 --near-map  # night, snow snow_unknown, 5 GB
Bags_Perception_Specific/pano_lidar_cc_20261114_133353/pano_lidar_cc_20261114_133353_0.mcap all --expect-cameras 6 --near-map  # day, snow possible, 12 GB
recording_20260309_211754/recording_20260309_211754_0.mcap pano8 --expect-cameras 8 --near-map  # day, snow possible, 20 GB
"""

PLANS = dict(all=PLAN_ALL, b=PLAN_B, smoke=PLAN_SMOKE)


def parse_plan(text):
    """Parse plan text into an ordered {split: [(camera set, extra args)]} mapping."""
    jobs = OrderedDict()
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        parts = shlex.split(line)
        if len(parts) < 2:
            sys.exit(f'plan line {n}: need "<split path> <camera set> [options]"')
        jobs.setdefault(parts[0], []).append((parts[1], parts[2:]))
    return jobs


def load_plan(name_or_path):
    """A built-in plan name (all, b, smoke) or a path to a custom plan file."""
    p = Path(name_or_path).expanduser()
    if p.is_file():
        return parse_plan(p.read_text()), p.name
    if name_or_path in PLANS:
        return parse_plan(PLANS[name_or_path]), f'{name_or_path} plan'
    sys.exit(f'unknown plan "{name_or_path}" (use all, b, smoke or a plan file)')


def run_name(split, camset):
    tag = camset if camset in PRESETS else 'cams' + str(len(camset.split(',')))
    return f'{Path(split).stem}__{tag}'


# --------------------------------------------------------------------------- docker helpers
def docker_user():
    """--user for docker run, except under rootless Docker (SLURM clusters), where container root already is the
    calling user and any other UID cannot write the bind-mounted run directories."""
    r = subprocess.run(['docker', 'info', '--format', '{{.SecurityOptions}}'], stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, text=True)
    return [] if 'rootless' in r.stdout else ['--user', f'{os.getuid()}:{os.getgid()}']


def docker_base(gpus='all'):
    """Common `docker run` arguments for the GPU stages."""
    return ['docker', 'run', '--rm', '--gpus', gpus, '--ipc=host', *docker_user(),
            '-e', 'HOME=/tmp', '-e', 'MPLCONFIGDIR=/tmp', '-e', 'PYTHONDONTWRITEBYTECODE=1',
            '-e', 'PYTHONWARNINGS=ignore']


def ensure_docker():
    if not shutil.which('docker'):
        sys.exit('docker is required but was not found on PATH')
    r = subprocess.run(['docker', 'info', '--format', '{{.ServerVersion}}'], stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, text=True)
    if r.returncode:
        sys.exit('Docker daemon is not reachable; on a SLURM node run slurm-start-dockerd.sh first')


def ensure_rclone_remote():
    if not shutil.which('rclone'):
        sys.exit('rclone is required to download the bags; install it or pass a local .mcap path')
    if 'gdrive:' not in subprocess.check_output(['rclone', 'listremotes'], text=True).splitlines():
        sys.exit('rclone has no remote named "gdrive" (see fine-tuning/README.md)')


def fetch_weight(remote_path, dest):
    """Download one file from the weights Drive folder with rclone."""
    dest = Path(dest)
    if dest.is_file():
        return dest
    ensure_rclone_remote()
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'>> Downloading {remote_path} -> {dest}', flush=True)
    subprocess.run(['rclone', 'copyto', '--drive-root-folder-id', WEIGHTS_FOLDER_ID,
                    f'gdrive:{remote_path}', str(dest) + '.part'], check=True)
    Path(str(dest) + '.part').replace(dest)
    return dest


def pull_image(image):
    r = subprocess.run(['docker', 'image', 'inspect', image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode:
        print(f'>> Pulling {image}', flush=True)
        subprocess.run(['docker', 'pull', image], check=True)


def find_gpu(images=None):
    """Return a docker --gpus value that PyTorch can actually use (nvidia-smi may list GPUs CUDA cannot open)."""
    cargo = os.environ.get('SEMVECNET_DOCKER_GPUS')
    if cargo:
        return cargo
    image = SVN_IMAGE
    pull_image(image)
    uuids = subprocess.run(['docker', 'run', '--rm', '--gpus', 'all', '--entrypoint', 'nvidia-smi', image,
                            '--query-gpu=uuid', '--format=csv,noheader'], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True).stdout
    candidates = [f'"device={d}"' for d in os.environ.get('CUDA_VISIBLE_DEVICES', '').replace(',', ' ').split()]
    candidates += [f'"device={u}"' for u in uuids.split()]
    candidates.append('all')
    for c in candidates:
        r = subprocess.run(['docker', 'run', '--rm', '--gpus', c, image, 'python', '-c', GPU_CHECK],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        r = r.strip().splitlines()[-1] if r.strip() else ''
        print(f'  --gpus {c}: {r or "no output"}', flush=True)
        if r.startswith('OK'):
            return c
    sys.exit('PyTorch cannot use any GPU inside Docker; see the lines above')


# --------------------------------------------------------------------------- MCAP / download helpers
def mcap_seconds(path):
    """Read the recording duration from the MCAP summary, without scanning the bag."""
    try:
        with Path(path).open('rb') as f:
            footer = f.seek(-37, os.SEEK_END)
            tail = f.read(37)
            if tail[-8:] != b'\x89MCAP0\r\n' or tail[0] != 0x02:
                return None
            start = struct.unpack_from('<Q', tail, 9)[0]
            if not 0 < start < footer:
                return None
            f.seek(start)
            while f.tell() + 9 <= footer:
                op, size = struct.unpack('<BQ', f.read(9))
                if f.tell() + size > footer:
                    return None
                if op == 0x0B and size >= 42:
                    t0, t1 = struct.unpack_from('<QQ', f.read(42), 26)
                    return (t1 - t0) / 1e9
                f.seek(size, os.SEEK_CUR)
    except (OSError, struct.error):
        pass
    return None


def download(split, cache, live=False):
    """Return (local path, was_downloaded). A local .mcap is used as-is; otherwise rclone pulls it from Drive."""
    local = Path(split).expanduser()
    if local.is_file() or local.is_dir():
        return local, False
    dst = Path(cache) / Path(split).name
    if dst.is_file():
        return dst, True
    dst.parent.mkdir(parents=True, exist_ok=True)
    ensure_rclone_remote()
    t = time.time()
    cmd = ['rclone', 'copyto', '--drive-root-folder-id', BAGS_FOLDER_ID, f'gdrive:{split}', str(dst),
           '--multi-thread-streams', '8']
    if live and sys.stdout.isatty():
        cmd += ['--progress', '--stats', '5s']
    elif live:
        cmd += ['--stats', '30s', '--stats-one-line', '--stats-log-level', 'NOTICE']
    r = subprocess.run(cmd, stderr=None if live else subprocess.PIPE, text=True)
    if r.returncode != 0 or not dst.is_file():
        err = '\n'.join(l for l in (r.stderr or '').splitlines() if 'NOTICE' not in l)
        raise RuntimeError(f'rclone did not produce {dst.name} (exit {r.returncode}): {err[-500:]}')
    print(f'  downloaded {dst.name} ({dst.stat().st_size / 1e9:.1f} GB, {time.time() - t:.0f}s)', flush=True)
    return dst, True


def progress(label, fraction, detail=''):
    n = int(max(0, min(fraction, 1)) * 24)
    print(f'[{("=" * n).ljust(24, ".")}] {label} {detail}'.rstrip(), flush=True)


def seed_static_tf(runs, split, camset, out):
    """Copy static_tf.json (sensor mounts) from an earlier split of the same recording into `out`: only a
    recording's first split has /tf_static, so later splits otherwise skip every sweep with 'no TF'."""
    out = Path(out)
    if (out / 'static_tf.json').is_file():
        return
    recording = re.sub(r'_\d+$', '', Path(split).stem)
    donors = sorted(Path(runs).glob(f'{recording}_*__{camset}/static_tf.json'), key=lambda p: p.stat().st_mtime)
    if donors:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(donors[-1], out / 'static_tf.json')
        print(f'  static TF from {donors[-1].parent.name}', flush=True)


def off_route(out):
    """True when stage 1 made no map because (almost) every sweep was off the --near-map map."""
    log = Path(out) / 'stage1.log'
    if not log.is_file():
        return False
    for line in reversed(log.read_text(errors='replace').splitlines()):
        if line.startswith('Done: 0 semantic maps'):
            counts = re.findall(r"'([^']+)': (\d+)", line.split('skipped:', 1)[-1])
            off = sum(int(n) for k, n in counts if 'near-map' in k)
            return off > 0 and off >= 0.9 * sum(int(n) for _, n in counts)
    return False


def read_offset_version():
    return OFFSET_VERSION
