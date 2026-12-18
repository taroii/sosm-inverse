#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SOLVER_STAGES="convergence noise mesh start operating criterion paired offset"
ALL_STAGES="$SOLVER_STAGES tables figures"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
K=4
N=16
SIGMA=1e-3
PRIOR=1.4286

usage() {
    cat <<'TEXT'
usage: bash scripts/run_all.sh STAGE [STAGE ...]
       bash scripts/run_all.sh all

  all          every stage below, in the order listed
  (no stage)   list the stages and the converged runs present, and run nothing

stages:
  convergence  reference convergence table in two and three dimensions (setup)
  noise        direct optimization against the noise level (noise table)
  mesh         direct optimization against the inversion mesh (mesh table)
  start        direct optimization from six further starting guesses
  operating    direct optimization at three further true diffusivities
  criterion    three-solve criterion across meshes, sensors, fields, operating points
  paired       Picard and direct optimization on the same noise seeds
  offset       predicted against observed offset, needs the runs of "paired"
  tables       every number reported in the paper, written to tables.log
  figures      the four figures, written to figures/

converged runs present (have/expected):
TEXT
    python scripts/records.py | awk '{ printf "  %-12s %s/%s\n", $1, $2, $3 }'
}

warn() { echo "WARNING: $*" >&2; }

count() { python scripts/records.py | awk -v s="$1" '$1 == s { print $2 "/" $3 }'; }

complete() { python scripts/records.py | awk -v s="$1" '$1 == s { ok = ($2 >= $3) } END { exit !ok }'; }

needs() {
    local stage="$1" dep="$2" what="$3"
    if ! complete "$dep"; then
        warn "stage \"$stage\" uses $what from stage \"$dep\", which has $(count "$dep") converged runs."
        warn "Run \"$dep\" first, or the results for \"$stage\" will be partial."
    fi
}

require_solver() {
    if ! python -c "import firedrake" >/dev/null 2>&1; then
        echo "ERROR: Firedrake is not importable. Run: source scripts/env.sh" >&2
        exit 1
    fi
    if [ "${OMP_NUM_THREADS:-unset}" != "1" ]; then
        echo "ERROR: OMP_NUM_THREADS is ${OMP_NUM_THREADS:-unset}, expected 1." >&2
        echo "       Run: source scripts/env.sh" >&2
        exit 1
    fi
    if [ -n "$(git status --porcelain)" ]; then
        echo "ERROR: the git tree has uncommitted changes." >&2
        echo "       Every run records its commit and refuses to start otherwise. Commit first." >&2
        exit 1
    fi
}

OK=0
FAILED=0
LOG=/dev/null

begin() {
    LOG="$2"
    OK=0
    FAILED=0
    { echo; echo "############ $(date -u +%Y-%m-%dT%H:%M:%SZ)  $1  \
sha=$(git rev-parse --short HEAD) ############"; } >>"$LOG"
    echo
    echo "STAGE $1  $(date -u +%H:%M:%SZ)  log: $LOG"
}

finish() { echo "stage $1: $OK ok, $FAILED failed"; }

run() {
    local label="$1"; shift
    local t0; t0=$(date +%s)
    { echo; echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ)  $label"; echo "    $*"; } >>"$LOG"
    if "$@" >>"$LOG" 2>&1; then
        OK=$((OK + 1))
        printf '  ok    %-44s %5ds\n' "$label" "$(( $(date +%s) - t0 ))"
    else
        FAILED=$((FAILED + 1))
        printf '  FAIL  %-44s %5ds   (see %s)\n' "$label" "$(( $(date +%s) - t0 ))" "$LOG"
    fi
}

probe() {
    local label="$1"; shift
    local t0; t0=$(date +%s)
    { echo; echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ)  $label"; echo "    $*"; } >>"$LOG"
    if "$@" >>"$LOG" 2>&1; then
        printf '  ran   %-44s %5ds   solve converged\n' "$label" "$(( $(date +%s) - t0 ))"
    else
        printf '  ran   %-44s %5ds   solve did not converge\n' "$label" "$(( $(date +%s) - t0 ))"
    fi
}

scaled() { awk -v t="$1" -v f="$2" 'BEGIN { printf "%.6g", f * t }'; }

stage_convergence() {
    begin convergence convergence.log
    run "convergence d=2" python src/convergence.py --d 2 --k "$K" --N0 8 --loops 5
    run "convergence d=3" python src/convergence.py --d 3 --k "$K" --mesh-type hex \
        --N0 2 --loops 3
    finish convergence
}

stage_noise() {
    begin noise noise.log
    run "gradient check" python src/invert.py --k "$K" --N "$N" --d 2 --sigma 1e-3 \
        --seed 0 --D-init 1.2 --D-prior "$PRIOR" --check-gradient
    for s in 1e-4 3e-4 1e-3 3e-3 1e-2; do
        for seed in $SEEDS; do
            run "sigma=$s seed=$seed" python src/invert.py --sigma "$s" --seed "$seed" \
                --k "$K" --N "$N" --d 2 --D-init 1.2 --D-prior "$PRIOR"
        done
    done
    finish noise
}

stage_mesh() {
    begin mesh mesh.log
    for n in 8 16 32 64; do
        for seed in $SEEDS; do
            run "N=$n seed=$seed" python src/invert.py --N "$n" --k "$K" --seed "$seed" \
                --sigma 1e-3 --d 2 --D-init 1.2 --D-prior "$PRIOR"
        done
    done
    finish mesh
}

stage_start() {
    needs start noise "the runs started at D_init = 1.2"
    begin start start.log
    for init in 0.6 0.8 1.5 2.5 4.0 8.0; do
        for seed in $SEEDS; do
            run "D_init=$init seed=$seed" python src/invert.py --D-init "$init" \
                --seed "$seed" --k "$K" --N "$N" --sigma 1e-3 --d 2 --D-prior "$PRIOR"
        done
    done
    finish start
}

stage_operating() {
    needs operating noise "the runs at D_true = 1"
    begin operating operating.log
    local t di dp
    for t in 0.6 2.0 4.0; do
        di=$(scaled "$t" 1.2)
        dp=$(scaled "$t" "$PRIOR")
        run "gradient check D_true=$t" python src/invert.py --D-true "$t" \
            --D-init "$di" --D-prior "$dp" --k "$K" --N "$N" --d 2 --sigma 1e-3 \
            --seed 0 --check-gradient
        for seed in $SEEDS; do
            run "D_true=$t seed=$seed" python src/invert.py --D-true "$t" \
                --D-init "$di" --D-prior "$dp" --seed "$seed" --k "$K" --N "$N" \
                --sigma 1e-3 --d 2
        done
    done
    finish operating
}

stage_criterion() {
    begin criterion criterion-sweep.log
    local n s f t
    for n in 8 16 32; do
        run "mesh N=$n" python src/diag_picard.py --k "$K" --N "$n" --gauge-aware
    done
    for s in 3 4 6 8 10; do
        run "sensors=$((s * s))" python src/diag_picard.py --k "$K" --N "$N" \
            --sensors "$s" --gauge-aware
    done
    for f in mu_1 mu_2 p; do
        run "field=$f" python src/diag_picard.py --k "$K" --N "$N" --field "$f" \
            --gauge-aware
    done
    for t in 0.48 0.6 0.8 1.0 1.5 2.0 3.0 5.0; do
        run "D_true=$t" python src/diag_picard.py --k "$K" --N "$N" --D-true "$t" \
            --gauge-aware
    done
    probe "D_true=0.45" python src/diag_picard.py --k "$K" --N "$N" --D-true 0.45 \
        --gauge-aware
    finish criterion
}

stage_paired() {
    needs paired criterion "the predicted rates"
    begin paired paired.log
    local t di seed
    for t in 2.0 0.6 1.0; do
        di=$(scaled "$t" 1.2)
        for seed in $SEEDS; do
            run "picard D_true=$t seed=$seed" python src/picard.py --D-true "$t" \
                --D-init "$di" --seed "$seed" --sigma "$SIGMA" --k "$K" --N "$N" \
                --rounds 18
        done
    done
    for seed in $SEEDS; do
        run "picard sensors=64 seed=$seed" python src/picard.py --sensors 8 \
            --seed "$seed" --sigma "$SIGMA" --k "$K" --N "$N" --rounds 18
    done
    for t in 0.6 1.0 2.0; do
        di=$(scaled "$t" 1.2)
        for seed in $SEEDS; do
            run "direct mu_2 D_true=$t seed=$seed" python src/invert.py --field mu_2 \
                --D-true "$t" --D-init "$di" --seed "$seed" --sigma "$SIGMA" \
                --k "$K" --N "$N"
        done
    done
    finish paired
}

stage_offset() {
    needs offset paired "the Picard and direct runs"
    local sha="${PICARD_SHA:-$(python scripts/records.py picard-sha)}"
    if [ -z "$sha" ]; then
        warn "stage \"offset\" found no Picard runs and is skipped. Run \"paired\" first."
        return
    fi
    begin offset offset.log
    echo "  pairing with the Picard runs of commit $sha"
    local t
    for t in 0.6 1.0 2.0; do
        run "offset D_true=$t" python src/diag_offset.py --D-true "$t" \
            --seeds $SEEDS --picard-sha "$sha"
    done
    finish offset
}

stage_tables() {
    local stage
    for stage in $SOLVER_STAGES; do
        complete "$stage" || warn "stage \"$stage\" has $(count "$stage") converged runs. The tables use the runs present."
    done
    if ! python -c "import numpy, scipy" >/dev/null 2>&1; then
        echo "ERROR: numpy and scipy are needed for the tables." >&2
        exit 1
    fi
    echo
    echo "STAGE tables  output: tables.log"
    python scripts/tables.py | tee tables.log
}

stage_figures() {
    local stage
    for stage in criterion paired offset; do
        complete "$stage" || warn "stage \"$stage\" has $(count "$stage") converged runs. The figures use the runs present."
    done
    if ! python -c "import numpy, matplotlib" >/dev/null 2>&1; then
        echo "ERROR: numpy and matplotlib are needed for the figures." >&2
        exit 1
    fi
    echo
    echo "STAGE figures"
    python scripts/figures.py
}

if [ "$#" -eq 0 ]; then
    usage
    exit 0
fi

REQUESTED="$*"
[ "$REQUESTED" = "all" ] && REQUESTED="$ALL_STAGES"

for stage in $REQUESTED; do
    case " $ALL_STAGES " in
        *" $stage "*) ;;
        *) echo "unknown stage: $stage" >&2; usage >&2; exit 2 ;;
    esac
done

for stage in $REQUESTED; do
    case " $SOLVER_STAGES " in
        *" $stage "*) require_solver; break ;;
    esac
done

for stage in $REQUESTED; do
    "stage_$stage"
done
