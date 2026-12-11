# Sourced by the other lab scripts. Moves to the repo root and activates the venv.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VENV="${VENV:-.venv-lab}"
if [ ! -f "$VENV/bin/activate" ]; then
  echo "No venv at $VENV: run lab/setup.sh first" >&2; exit 1
fi
source "$VENV/bin/activate"
DATASET="${DATASET:-cifar10}"

# The five models of the plan: number -> train.py arguments and output folder name.
model_args() {
  case "$1" in
    1) echo "linear" ;;
    2) echo "cosine" ;;
    3) echo "linear --prediction v" ;;
    4) echo "linear --time unit" ;;
    5) echo "flow --prediction velocity" ;;
    *) echo "unknown model $1 (use 1-5)" >&2; return 1 ;;
  esac
}
model_name() {
  case "$1" in
    1) echo "${DATASET}_linear" ;;
    2) echo "${DATASET}_cosine" ;;
    3) echo "${DATASET}_linear_v" ;;
    4) echo "${DATASET}_linear_unit" ;;
    5) echo "${DATASET}_flow_velocity" ;;
    *) echo "unknown model $1 (use 1-5)" >&2; return 1 ;;
  esac
}
