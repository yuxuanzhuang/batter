#!/bin/bash

# # AMBER Constants
PMEMD_EXEC=${PMEMD_EXEC:-pmemd.cuda}
PMEMD_MPI_EXEC=${PMEMD_MPI_EXEC:-pmemd.cuda.MPI}
PMEMD_DPFP_EXEC=${PMEMD_DPFP_EXEC:-pmemd.cuda_DPFP}
PMEMD_CPU_EXEC=${PMEMD_CPU_EXEC:-pmemd}
SANDER_EXEC=${SANDER_EXEC:-sander}
MPI_EXEC=${MPI_EXEC:-mpirun}
MPI_FLAGS=${MPI_FLAGS:-}
CPPTRAJ_EXEC=${CPPTRAJ_EXEC:-cpptraj}

PRMTOP="full_merged.prmtop"
N_WINDOWS=NWINDOWS
PFOLDER="."
PFOLDER_ABS=$(cd "${PFOLDER}" 2>/dev/null && pwd -P)
overwrite=${OVERWRITE:-0}
COMP=${COMP:-$(basename "$PWD")}
log_file="${PFOLDER}/run.log"
retry=${RETRY_COUNT:-${RETRY:-}}

if [[ ! -f ./check_run.bash ]]; then
    echo "[ERROR] Missing check_run.bash in ${PFOLDER}; cannot continue."
    exit 1
fi
source ./check_run.bash

if ! declare -F production_is_complete >/dev/null 2>&1; then
production_is_complete() {
    local current_ps=$1
    local total_ps=$2
    local dt_ps=${3:-0}

    awk -v cur="$current_ps" -v tot="$total_ps" -v dt="$dt_ps" '
        BEGIN {
            tol = dt * 0.5
            if (tol < 1e-6) {
                tol = 1e-6
            }
            exit !((cur + tol) >= tot)
        }
    '
}
fi

# Select the newest valid numbered restart within one window.
select_window_restart_name() {
    local win_dir=$1
    local start_ps=$2
    local retry_count=${3:-}

    (
        cd "$win_dir" || exit 1
        select_valid_md_restart "eq.rst7" "$start_ps" "$retry_count" >&2
        printf "%s\n" "$SELECTED_MD_RESTART"
    )
}

# Execute the command without echoing the launch line
print_and_run() {
    eval "$@"
}

# AMBER only supports MC-water moves for grouped runs when REMD is enabled.
# Keep the production template unchanged, but force MC water off in the
# transient input used by this non-REMD batch launcher.
disable_mcwat_for_non_remd_batch() {
    awk '
        {
            line = $0
            if (tolower(line) ~ /^[[:space:]]*mcwat[[:space:]]*=/) {
                print "  mcwat = 0,"
                next
            }
            print line
        }
    '
}

# Prefer the path-rewritten batch input whenever it exists.  Falling back to
# mdin-template is valid only when no batch copy was generated; an existing
# empty/corrupt batch copy must not be silently replaced because its DISANG and
# other relative paths differ when launched from the component directory.
batch_template_for_window() {
    local win=$1
    local preferred="${PFOLDER}/${win}/mdin-batch-template"
    local fallback="${PFOLDER}/${win}/mdin-template"

    if [[ -e "$preferred" || -L "$preferred" ]]; then
        if [[ ! -f "$preferred" || ! -s "$preferred" ]]; then
            echo "[ERROR] Existing batch template is empty or invalid: $preferred" >&2
            return 1
        fi
        printf '%s\n' "$preferred"
        return 0
    fi

    if [[ ! -f "$fallback" || ! -s "$fallback" ]]; then
        echo "[ERROR] Missing or empty mdin template in ${win}; cannot continue." >&2
        return 1
    fi
    printf '%s\n' "$fallback"
}

reduce_dt_for_batch_windows() {
    local stage=$1
    local retry_count=${2:-${RETRY_COUNT:-${RETRY:-0}}}
    local dec=${3:-0.001}

    if [[ $retry_count -lt 3 ]]; then
        return 0
    fi

    local i win tmpl
    for ((i = 0; i < N_WINDOWS; i++)); do
        win=$(printf "%s%02d" "${COMP}" "$i")
        tmpl=$(batch_template_for_window "$win") || return 1
        reduce_dt_on_failure "$tmpl" "$dec" "${stage} (${win})" "$retry_count" || return 1
    done
}

if [[ -f ${PFOLDER}/FINISHED ]]; then
    echo "Simulation is complete."
    exit 0
fi

if [[ -f ${PFOLDER}/FAILED ]]; then
    rm -f ${PFOLDER}/FAILED
fi

reset_attempt_failed_archive_marker
archive_existing_log_file "$log_file"

# Determine progress from the first window
WIN0=$(printf "%s%02d" "${COMP}" 0)
tmpl0=$(batch_template_for_window "$WIN0") || exit 1

for ((i = 0; i < N_WINDOWS; i++)); do
    win=$(printf "%s%02d" "${COMP}" "$i")
    tmpl=$(batch_template_for_window "$win") || exit 1
    if ! apply_retry_dt_reduction "$tmpl" "$retry" 0.001 "batch startup"; then
        echo "[ERROR] Failed to prepare mdin template in ${win}."
        exit 1
    fi
done

total_steps=$(parse_total_steps "$tmpl0") || { echo "[ERROR] Failed to parse total_steps from $tmpl0"; exit 1; }
dt_ps=$(parse_required_dt_ps "$tmpl0") || { echo "[ERROR] Failed to parse dt from $tmpl0"; exit 1; }
target_dt_ps=$(parse_required_target_dt_ps "$tmpl0") || { echo "[ERROR] Failed to parse target_dt from $tmpl0"; exit 1; }
chunk_steps=$(scaled_nstlim_for_dt "$tmpl0" "$dt_ps") || { echo "[ERROR] Failed to parse nstlim from $tmpl0"; exit 1; }
total_ps=$(awk -v s="$total_steps" -v dt="$target_dt_ps" 'BEGIN{printf "%.6f\n", s*dt}')

production_start_marker="${PFOLDER}/${WIN0}/production-start.ps"
start_ps=$(production_start_ps "$production_start_marker" "${PFOLDER}/${WIN0}/eq.rst7")
restart_name=$(select_window_restart_name "${PFOLDER}/${WIN0}" "$start_ps" "$retry") || exit 1
if [[ ! -s "${PFOLDER}/${WIN0}/${restart_name}" ]]; then
    echo "[ERROR] Missing restart file ${WIN0}/${restart_name}; cannot continue."
    exit 1
fi
restart_ps=$(completed_time_ps_from_rst "${PFOLDER}/${WIN0}/${restart_name}")
[[ -z $restart_ps ]] && restart_ps=0
current_ps=$(production_elapsed_ps "$restart_ps" "$start_ps")
[[ -z $current_ps ]] && current_ps=0

last_idx=$(latest_md_index "${PFOLDER}/${WIN0}/md-*.out")
[[ $last_idx -lt 0 ]] && last_idx=0
restart_seg_idx=0
if parsed_restart_seg_idx=$(md_segment_index_from_restart "$restart_name" 2>/dev/null); then
    restart_seg_idx=$parsed_restart_seg_idx
fi
(( restart_seg_idx > last_idx )) && last_idx=$restart_seg_idx

echo "${PFOLDER_ABS}: Current completed production time: ${current_ps} ps / ${total_ps} ps (restart=${restart_ps} ps, start=${start_ps} ps, dt=${dt_ps} ps)"

remaining_ps=$(awk -v tot="$total_ps" -v cur="$current_ps" 'BEGIN{printf "%.6f\n", tot-cur}')
remaining_steps=$(remaining_steps_from_time "$total_ps" "$current_ps" "$dt_ps")
if can_skip_short_final_tail "$total_ps" "$current_ps" "$remaining_ps"; then
    remaining_steps=0
    current_ps="$total_ps"
fi

if (( remaining_steps > 0 )); then
    run_steps=$remaining_steps
    if (( run_steps > chunk_steps )); then
        run_steps=$chunk_steps
    fi
    run_ps=$(awk -v s="$run_steps" -v dt="$dt_ps" 'BEGIN{printf "%.6f\n", s*dt}')

    seg_idx=$((last_idx + 1))
    first_run=$([[ $restart_name == "eq.rst7" ]] && echo 1 || echo 0)
    out_tag=$(printf "md-%02d" "$seg_idx")
    rst_out="${out_tag}.rst7"

    # Build per-window mdin and groupfile for this segment
    groupfile="${PFOLDER}/mdin.in.groupfile"
    : > "$groupfile"
    for ((i = 0; i < N_WINDOWS; i++)); do
        win=$(printf "%s%02d" "${COMP}" "$i")
        tmpl=$(batch_template_for_window "$win") || exit 1
        current_mdin="${PFOLDER}/${win}/mdin-current"
        cmass_file=$(printf "cmass-%02d.txt" "$seg_idx")
        dumpave_file="${win}/${cmass_file}"
        write_mdin_current "$tmpl" "$run_steps" "$first_run" "$current_mdin" "$retry" "" "$dumpave_file" \
            | disable_mcwat_for_non_remd_batch > "$current_mdin"

        window_start_ps=$(production_start_ps "${PFOLDER}/${win}/production-start.ps" "${PFOLDER}/${win}/eq.rst7")
        rst_in=$(select_window_restart_name "${PFOLDER}/${win}" "$window_start_ps" "$retry") || exit 1
        if [[ ! -s "${win}/${rst_in}" ]]; then
            echo "[ERROR] Missing restart file ${win}/${rst_in}; cannot continue."
            exit 1
        fi
        window_restart_ps=$(completed_time_ps_from_rst "${win}/${rst_in}")
        if ! awk -v got="$window_restart_ps" -v expected="$restart_ps" -v dt="$dt_ps" '
            BEGIN {
                delta = got - expected
                if (delta < 0) delta = -delta
                tol = dt * 0.5
                if (tol < 1e-6) tol = 1e-6
                exit !(delta <= tol)
            }
        '; then
            echo "[ERROR] Restart time mismatch for ${win}/${rst_in}: ${window_restart_ps} ps; expected ${restart_ps} ps."
            exit 1
        fi

        reference="${WIN0}/eq.rst7"
        if [[ "$COMP" == "y" ]] && ! grep -Fxq 'Co-alchemical ion positional restraint' "$tmpl"; then
            reference="${win}/eq.rst7"
        fi
        check_production_restraint_reference "$current_mdin" "${PFOLDER}/$reference" "${PFOLDER}/${win}" || exit 1
        echo "-O -i ${win}/mdin-current -p ${win}/${PRMTOP} -c ${win}/${rst_in} -o ${win}/${out_tag}.out -r ${win}/${rst_out} -x ${win}/${out_tag}.nc -ref ${reference} -inf ${win}/mdinfo -l ${win}/${out_tag}.log -e ${win}/${out_tag}.mden" >> "$groupfile"
    done

    # Build an MPI launch prefix that works for mpirun or srun.
    if [[ -z "${MPI_FLAGS}" ]]; then
        mpi_base=$(echo "${MPI_EXEC}" | awk '{print $1}')
        mpi_base=${mpi_base##*/}
        if [[ "${mpi_base}" == srun* ]]; then
            MPI_FLAGS="-n ${N_WINDOWS}"
        else
            MPI_FLAGS="-np ${N_WINDOWS} --oversubscribe"
        fi
    fi
    MPI_LAUNCH="${MPI_EXEC} ${MPI_FLAGS}"

    print_and_run "$MPI_LAUNCH ${PMEMD_MPI_EXEC} -ng ${N_WINDOWS} -groupfile ${groupfile} >> \"$log_file\" 2>&1"
    rc=$?
    echo "[INFO] pmemd step rc=$rc dir=${PFOLDER_ABS} at $(date)" | tee -a "$log_file"
    if (( rc != 0 )); then
        echo "[ERROR] pmemd failed in ${PFOLDER_ABS}; skipping post-step" | tee -a "$log_file"
        archive_failed_md_segment "$COMP" "$seg_idx" "$N_WINDOWS" "$PFOLDER" "$retry"
        reduce_dt_for_batch_windows "Batch segment ${seg_idx}" "$retry"
        exit $rc
    fi

    invalid_segment=0
    for ((i = 0; i < N_WINDOWS; i++)); do
        win=$(printf "%s%02d" "${COMP}" "$i")
        if [[ ! -s "${PFOLDER}/${win}/${rst_out}" ]]; then
            echo "[ERROR] Missing or empty restart after batch segment ${seg_idx}: ${win}/${rst_out}" | tee -a "$log_file"
            invalid_segment=1
        elif amber_output_has_numeric_failure "${PFOLDER}/${win}/${out_tag}.out"; then
            echo "[ERROR] Nonfinite energy or velocity limit exceeded in ${win}/${out_tag}.out" | tee -a "$log_file"
            invalid_segment=1
        fi
    done
    if (( invalid_segment )); then
        archive_failed_md_segment "$COMP" "$seg_idx" "$N_WINDOWS" "$PFOLDER" "$retry"
        reduce_dt_for_batch_windows "Batch segment ${seg_idx}" "$retry"
        exit 1
    fi
    restart_ps=$(completed_time_ps_from_rst "${PFOLDER}/${WIN0}/${rst_out}")
    [[ -z $restart_ps ]] && restart_ps=0
    current_ps=$(production_elapsed_ps "$restart_ps" "$start_ps")
    [[ -z $current_ps ]] && current_ps=0
else
    current_ps="$total_ps"
fi

if production_is_complete "$current_ps" "$total_ps" "$dt_ps"; then
    echo "FINISHED" > ${PFOLDER}/FINISHED
    echo "[INFO] Simulation complete; writing per-window FINISHED markers."
    for ((i = 0; i < N_WINDOWS; i++)); do
        win=$(printf "%s%02d" "${COMP}" "$i")
        echo "FINISHED" > "${PFOLDER}/${win}/FINISHED"
        echo "[INFO] ${win}: FINISHED"
    done
    exit 0
fi
echo "[INFO] Not finished yet; rerun to continue."
exit 0
