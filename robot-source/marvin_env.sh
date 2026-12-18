# Source this file from bash; paths are derived from this checkout.
marvin_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$marvin_project_dir/.venv-marvin/bin/activate"
export PYTHONPATH="$marvin_project_dir${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$marvin_project_dir/dependencies/XRoboToolkit-PC-Service-Pybind/lib/aarch64:/opt/apps/roboticsservice/SDK/arm64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset marvin_project_dir
