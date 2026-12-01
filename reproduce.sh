#!/usr/bin/env bash
set -euo pipefail

REPRO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPRO_PYTHON="${REPRO_PYTHON:-python3}"
REPRO_WORKERS="${REPRO_WORKERS:-2}"
REPRO_DRY_RUN=0

usage() {
  cat <<'HELP'
Usage: bash reproduce.sh [--dry-run] STAGE [stage arguments]

With no stage, this script prints help and runs no analyses.

  check              Numerical tests using saved targets, without participant CSVs
  search [options]   Independent global searches via fitting_stability.py
  assess [options]   Compare completed searches and check Monte Carlo precision
  refine [options]   Local resolution check, default 12,000 chains and seed 17
  publish [options]  Save assessed fits; use --require-fine for main fits
  predictions        Refresh figure data and condition predictions, preserving observations
  uncertainty [opts] Refresh local uncertainty and derivative diagnostics
  fitted-scenarios   Refresh reference, calibration and spread scenarios from checked fits
  paper-check        Check restricted figure and table updates without writing TeX
  paper-refresh      Update designated figure data and table rows, preserving prose
  compile            Compile existing TeX with latexmk
  scenarios          Run the separate fixed-setting general-model simulations
  raw-targets        Optional replacement of targets from Study 2 and Study 3 CSVs
  raw-observed       Optional observed analyses from Study 2, Study 3 and Study 4 CSVs

Main fitting order: search, assess, refine, assess, publish --require-fine.
Main global budgets: copying --maxiter 300; shared-source --maxiter 500.
Pass fitting_stability.py options such as --studies, --variants, --seeds,
--initialization and --workers. Additional starts may be needed for agreement.
Set REPRO_PYTHON for the interpreter and REPRO_WORKERS for scenario workers.
HELP
}

run_at() {
  local directory="$1"
  shift
  if (( REPRO_DRY_RUN )); then
    printf '(cd %q && ' "$directory"
    printf '%q ' "$@"
    printf ')\n'
  else
    (cd -- "$directory" && "$@")
  fi
}

python_stage() {
  local script="$1"
  shift
  run_at "$REPRO_ROOT" "$REPRO_PYTHON" "$REPRO_ROOT/$script" "$@"
}

no_arguments() {
  if (( $# )); then
    printf 'This stage takes no additional arguments. Use --dry-run before the stage name.\n' >&2
    exit 2
  fi
}

require_raw() {
  if (( REPRO_DRY_RUN )); then return; fi
  local study
  for study in "$@"; do
    if [[ ! -f "$REPRO_ROOT/data/Study${study}_Data.csv" ]]; then
      printf 'Missing participant data: data/Study%s_Data.csv. Saved-target stages do not need this file.\n' "$study" >&2
      exit 2
    fi
  done
}

if [[ "${1:-}" == "--dry-run" ]]; then
  REPRO_DRY_RUN=1
  shift
fi
stage="${1:-help}"
if (( $# )); then shift; fi

case "$stage" in
  help|-h|--help)
    usage
    ;;
  check)
    no_arguments "$@"
    for test_file in test_conditional_moments.py test_fitting_stability.py test_param_se.py; do
      run_at "$REPRO_ROOT" "$REPRO_PYTHON" -m unittest discover -s tests -p "$test_file"
    done
    ;;
  search|assess|publish)
    python_stage src/fitting_stability.py "$stage" "$@"
    ;;
  refine)
    python_stage src/fitting_stability.py refine --chains 12000 --simulation-seed 17 "$@"
    ;;
  predictions)
    no_arguments "$@"
    python_stage src/figure_data.py
    python_stage src/conditions.py --predictions-only
    ;;
  uncertainty)
    python_stage src/param_se.py "$@"
    ;;
  fitted-scenarios)
    no_arguments "$@"
    python_stage src/reference_sensitivity.py --workers "$REPRO_WORKERS"
    python_stage src/calibration_sensitivity.py
    python_stage src/sb_sensitivity.py
    ;;
  paper-check)
    no_arguments "$@"
    paper_status=0
    for script in paper/refresh_fitted_figures.py paper/refresh_fitted_tables.py; do
      if python_stage "$script" --check; then
        :
      else
        check_status=$?
        if (( check_status > paper_status )); then paper_status=$check_status; fi
      fi
    done
    exit "$paper_status"
    ;;
  paper-refresh)
    no_arguments "$@"
    python_stage paper/refresh_fitted_figures.py
    python_stage paper/refresh_fitted_tables.py
    ;;
  compile)
    no_arguments "$@"
    run_at "$REPRO_ROOT/paper" latexmk -pdf main.tex
    ;;
  scenarios)
    no_arguments "$@"
    for script in network_experiments.py drift.py drift_size.py drift_rules.py robust.py \
                  network_snapshot.py asymmetry.py asymmetry_b.py netci.py; do
      run_at "$REPRO_ROOT/src" "$REPRO_PYTHON" "$script"
    done
    python_stage src/repeated_sensitivity.py --workers "$REPRO_WORKERS"
    ;;
  raw-targets)
    no_arguments "$@"
    require_raw 2 3
    run_at "$REPRO_ROOT/src" "$REPRO_PYTHON" targets.py
    run_at "$REPRO_ROOT/src" "$REPRO_PYTHON" subset_targets.py
    ;;
  raw-observed)
    no_arguments "$@"
    require_raw 2 3 4
    for script in day_effects.py ai_sensitivity.py text_examples.py; do
      run_at "$REPRO_ROOT/src" "$REPRO_PYTHON" "$script"
    done
    python_stage src/conditions.py
    ;;
  *)
    printf 'Unknown stage: %s\n' "$stage" >&2
    usage >&2
    exit 2
    ;;
esac
