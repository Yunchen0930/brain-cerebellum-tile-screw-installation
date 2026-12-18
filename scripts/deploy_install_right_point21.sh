#!/usr/bin/env bash
# Install the audited driver bundle. By default, only install the commissioning entry.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
files=(tile_stage_runner.py install_right_point21.py)
case "${1:-}" in
  "") ;;
  --full) files+=(install_right_driver.py install_right_geometry.py install_right_transport.py install_right_perception.py tile_station_check.py) ;;
  *) printf 'Usage: %s [--full]\n' "$0" >&2; exit 2 ;;
esac
for file in "${files[@]}"; do
  test -s "$root/remote/$file"
done
tar -c \
  -C "$root/remote" "${files[@]}" \
  -C "$root/robot-source" install_right_profile.json |
  ssh -o ConnectTimeout=5 ubuntu@192.168.31.69 '
    set -eu
    install_dir="$HOME/kxd_ops/install_right_v1"
    mkdir -p "$install_dir"
    incoming="$(mktemp -d "$install_dir/.upload.XXXXXXXX")"
    cleanup() {
      rm -f -- "$incoming"/tile_stage_runner.py "$incoming"/tile_station_check.py \
        "$incoming"/install_right_*.py "$incoming"/install_right_profile.json
      rmdir -- "$incoming"
    }
    trap cleanup EXIT
    tar -xf - -C "$incoming"
    (
      flock -n 9
      install -m 600 "$incoming/tile_stage_runner.py" "$incoming"/install_right_*.py \
        "$incoming/install_right_profile.json" "$install_dir/"
      if test -f "$incoming/tile_station_check.py"; then
        install -m 600 "$incoming/tile_station_check.py" "$install_dir/"
      fi
    ) 9>"$HOME/.kxd-marvin-stage.lock"
    printf "Installed selected driver files in %s (no motion)\n" "$install_dir"
  '
