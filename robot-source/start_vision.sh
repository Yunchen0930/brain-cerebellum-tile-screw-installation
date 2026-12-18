#!/usr/bin/env bash
# 一个容器内启动右臂 / 左臂 / 头部三个感知节点。
#
# 用法：
#   ./start_vision.sh            # 启动
#   ./start_vision.sh stop
#   ./start_vision.sh restart
#   ./start_vision.sh status
#   ./start_vision.sh logs
#   ./start_vision.sh shell      # 另开交互壳（不打断已在跑的节点容器）
#   ./start_vision.sh topics
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-${HOME}/.Xauthority}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

log() { printf '[start_vision] %s\n' "$*"; }
die() { printf '[start_vision] ERROR: %s\n' "$*" >&2; exit 1; }

# 当前 shell 可能尚未刷新 docker 组（加组后未重新登录）；用 sg 兜底。
docker_cmd() {
  if docker info >/dev/null 2>&1; then
    docker "$@"
  elif command -v sg >/dev/null 2>&1 && getent group docker >/dev/null 2>&1; then
    sg docker -c "docker $(printf '%q ' "$@")"
  else
    die "无法访问 Docker（请执行: newgrp docker  或重新登录）"
  fi
}

compose() {
  docker_cmd compose "$@"
}

allow_x11() {
  if command -v xhost >/dev/null 2>&1; then
    xhost +local:docker >/dev/null 2>&1 || xhost +local: >/dev/null 2>&1 || true
  fi
}

usage() {
  awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
  exit 0
}

need_docker() {
  command -v docker >/dev/null 2>&1 || die "未找到 docker"
  docker_cmd info >/dev/null
  docker_cmd compose version >/dev/null
}

preflight() {
  need_docker
  if ! docker_cmd image inspect kexuedao:orin-jammy >/dev/null 2>&1; then
    [[ -f kexuedao_orin-jammy.tar.gz ]] || die "缺少镜像 kexuedao:orin-jammy"
    log "导入镜像…"
    docker_cmd load -i kexuedao_orin-jammy.tar.gz
  fi
  docker_cmd info 2>/dev/null | grep -qiE 'Runtimes:.*nvidia' || die "未配置 nvidia runtime"
  [[ -e /usr/local/cuda/lib64 ]] || die "缺少 /usr/local/cuda"
  mkdir -p data/result_images data/debug_holes
}

cmd="${1:-start}"
shift || true

case "$cmd" in
  -h|--help|help) usage ;;

  start|up|"")
    preflight
    allow_x11
    log "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}  DISPLAY=${DISPLAY}  一个容器跑三个节点"
    log "弹窗看图依赖 ros.show + X11；标注图 ./data/result_images/；holes.debug 额外写 ./data/debug_holes/"
    compose up -d kexuedao
    compose ps
    ;;

  stop|down)
    need_docker
    compose stop kexuedao || true
    compose rm -f kexuedao 2>/dev/null || true
    compose ps
    ;;

  restart)
    "$0" stop
    "$0" start
    ;;

  status|ps)
    need_docker
    compose ps
    docker_cmd inspect kexuedao >/dev/null 2>&1 && \
      docker_cmd top kexuedao -eo pid,cmd 2>/dev/null || true
    ;;

  logs|log)
    need_docker
    compose logs -f --tail=200 kexuedao
    ;;

  shell|bash)
    preflight
    allow_x11
    compose --profile shell run --rm kexuedao_shell bash
    ;;

  topics)
    command -v ros2 >/dev/null 2>&1 || die "宿主机无 ros2；可用: $0 shell"
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash 2>/dev/null || true
    ros2 topic list | grep -E '^/kexuedao/(right_arm|left_arm|head)/image_perception/' \
      || die "未发现话题（节点未起来或 ROS_DOMAIN_ID=${ROS_DOMAIN_ID} 不一致）"
    ;;

  *)
    die "未知命令: $cmd（见 --help）"
    ;;
esac
