#!/usr/bin/env bash
# Hardware info and Isaac Lab smoke tests on the GPU machine. Output goes to results/phase0/.
set -uo pipefail
mkdir -p results/phase0
export OMNI_KIT_ACCEPT_EULA=yes
{
  echo "== date";       date -u
  echo "== nvidia-smi"; nvidia-smi | sed '/Processes:/,$d'   # skip the process list, the machine is shared
  echo "== driver";     nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
  echo "== memory";     free -h
  echo "== disk";       df -h "${DATA_DISK:-.}"
  echo "== os";         lsb_release -a 2>/dev/null || cat /etc/os-release
  echo "== glibc";      ldd --version | head -1
  echo "== python";     python --version
  echo "== isaac";      python -c "import isaacsim, importlib.metadata as m; print('isaacsim', m.version('isaacsim'))" 2>&1 | tail -1
  python -c "import isaaclab, importlib.metadata as m; print('isaaclab', m.version('isaaclab'))" 2>&1 | tail -1
  echo "== franka tasks"
  python -c "from study.envs import launch, discover_task_ids; launch(); print('\n'.join(discover_task_ids()))" 2>&1 | grep -E "^Isaac[A-Za-z]*-.*Franka"
} | tee results/phase0/S0.txt

[ "${1:-}" = "--s0-only" ] && exit 0
python -m study.smoke steps --envs 1,16,64,256
python -m study.smoke cameras --envs 16,64
python -m study.smoke two-gpus
