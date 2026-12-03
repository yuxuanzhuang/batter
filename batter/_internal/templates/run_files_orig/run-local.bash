#!/bin/bash

# # AMBER Constants
PMEMD_EXEC=${PMEMD_EXEC:-pmemd.cuda}
PMEMD_CPU_MPI_EXEC=${PMEMD_CPU_MPI_EXEC:-pmemd.MPI}
PMEMD_DPFP_EXEC=${PMEMD_DPFP_EXEC:-pmemd.cuda_DPFP}
PMEMD_CPU_EXEC=${PMEMD_CPU_EXEC:-pmemd}
SANDER_EXEC=${SANDER_EXEC:-sander}
MPI_EXEC=${MPI_EXEC:-mpirun}
MPI_FLAGS=${MPI_FLAGS:-}
CPPTRAJ_EXEC=${CPPTRAJ_EXEC:-cpptraj}
PMEMD_GPU_FLAGS=${PMEMD_GPU_FLAGS:-}

# Define constants for filenames
PRMTOP="full_merged.prmtop"
PRMTOP_MERGED="full_merged.prmtop"
log_file="run.log"
INPCRD="full.inpcrd"
overwrite=${OVERWRITE:-0}
only_eq=${ONLY_EQ:-0}
check_sdr_minimum=0 # __BATTER_SDR_MINIMUM__
skip_window_eq=${SKIP_WINDOW_EQ:-0}
retry=${RETRY_COUNT:-${RETRY:-}}
if [[ -n ${RERUN_EQ_STEPS_AFTER_FAILURE+x} ]]; then
    rerun_eq_steps_after_failure=${RERUN_EQ_STEPS_AFTER_FAILURE}
else
    rerun_eq_steps_after_failure=auto
fi

# if retry is 5 during equilibration-only runs, use PMEMD_DPFP_EXEC instead of PMEMD_EXEC
if [[ $only_eq -eq 1 && $retry =~ ^[0-9]+$ && $retry -eq 5 ]]; then
    PMEMD_EXEC=${PMEMD_DPFP_EXEC}
fi

# Echo commands before executing them so the full invocation is visible
print_and_run() {
    echo "$@"
    local errexit_was_on=0
    case $- in
        *e*) errexit_was_on=1 ;;
    esac
    SIM_COMMAND_STATUS=0
    set +e
    eval "$@"
    SIM_COMMAND_STATUS=$?
    if [[ $errexit_was_on -eq 1 ]]; then
        set -e
    else
        set +e
    fi
    return 0
}

# Build an MPI launch prefix that works for mpirun or srun.
if [[ -z "${MPI_FLAGS}" ]]; then
    mpi_base=$(echo "${MPI_EXEC}" | awk '{print $1}')
    mpi_base=${mpi_base##*/}
    if [[ "${mpi_base}" == srun* ]]; then
        MPI_FLAGS="-n ${SLURM_JOB_CPUS_PER_NODE:-1}"
    else
        MPI_FLAGS="--oversubscribe -np ${SLURM_JOB_CPUS_PER_NODE:-1}"
    fi
fi
MPI_LAUNCH="${MPI_EXEC} ${MPI_FLAGS}"

source check_run.bash

if [[ -f FINISHED ]]; then
    echo "Simulation is complete."
    report_progress
    exit 0
fi
if [[ $rerun_eq_steps_after_failure != 1 ]]; then
    rm -f FAILED
fi

prior_failed=$(consume_prior_failure_marker)

if [[ $rerun_eq_steps_after_failure == 1 ]]; then
    prior_failed=1
elif [[ $rerun_eq_steps_after_failure == auto ]]; then
    rerun_eq_steps_after_failure=0
    if [[ $prior_failed -eq 1 ]]; then
        echo "[INFO] Prior failure marker found; preserving completed equilibration stages."
    elif [[ $only_eq -eq 1 && $retry =~ ^[0-9]+$ && $retry -gt 1 ]]; then
        echo "[INFO] Retry attempt ${retry} detected during equilibration-only run; preserving completed equilibration stages."
    fi
fi

should_skip_eq_step() {
    should_skip_completed_step "$1" "$2" "$overwrite" "$prior_failed" "$rerun_eq_steps_after_failure"
}

pre_equil_restart_is_complete() {
    [[ -s eqnpt_pre.rst7 ]] || return 1
    if is_amber_restart_path "eqnpt_pre.rst7" && ! amber_restart_is_complete "eqnpt_pre.rst7"; then
        return 1
    fi
    return 0
}

reset_minimization_after_failed_pre_equil() {
    if [[ $only_eq -ne 1 || $prior_failed -ne 1 ]]; then
        return 0
    fi
    if pre_equil_restart_is_complete; then
        return 0
    fi
    if [[ -s mini.rst7 || -s mini2.rst7 ]]; then
        echo "[INFO] Prior failure occurred before Pre equilibration completed; rerunning minimization instead of reusing mini.rst7/mini2.rst7."
        rm -f mini.rst7 mini.out mini.nc mini_noshake.in mini2.rst7 mini2.out mini2.nc
    fi
}

write_noshake_minimization_input() {
    local src=$1
    local dst=$2
    awk '
        /^[[:space:]]*ntf[[:space:]]*=/ { sub(/=[[:space:]]*[0-9]+,/, "= 1,") }
        /^[[:space:]]*ntc[[:space:]]*=/ { sub(/=[[:space:]]*[0-9]+,/, "= 1,") }
        { print }
    ' "$src" > "$dst"
}

minimization_failed_for_noshake_retry() {
    local out_file=$1
    local constraint_failure_pattern='Coordinate resetting.*(cannot be|was not|is not|could not be).*accomplished|try[[:space:]]+ntc[[:space:]]*=[[:space:]]*1|SHAKE[^[:alnum:]]+.*(cannot|could not|fail(ed|ure)?|error)|(cannot|could not|fail(ed|ure)?|error).*SHAKE'

    if [[ -f "$log_file" ]] && grep -Eqi "$constraint_failure_pattern" "$log_file"; then
        return 0
    fi
    if [[ -f "$out_file" ]] && grep -Eqi "$constraint_failure_pattern" "$out_file"; then
        return 0
    fi
    # Generic command failures and invalid/missing restarts are handled by
    # check_sim_failure.  Changing constraints is safe only for an explicit
    # SHAKE/coordinate-reset failure.
    return 1
}

run_minimization_cuda() {
    local mdin=$1
    local out_file=$2
    local rst_file=$3
    local nc_file=$4
    local coord=$5
    print_and_run "$PMEMD_DPFP_EXEC $PMEMD_GPU_FLAGS -O -i $mdin -p $PRMTOP_MERGED -c $coord -o $out_file -r $rst_file -x $nc_file -ref $coord >> \"$log_file\" 2>&1"
}

archive_existing_log_file "$log_file"
cleanup_stale_empty_md_artifacts relaxed
cleanup_zero_frame_md_trajectories "$retry"

report_progress

if [[ $only_eq -eq 1 ]]; then
    reset_minimization_after_failed_pre_equil

    # Minimization
    # if mini_eq is found use mini_eq.in
    if [[ -f mini_eq.in ]]; then
        echo "Using mini_eq.in for minimization."
    else
        echo "mini_eq.in not found, using mini.in instead."
        cp mini.in mini_eq.in
    fi
    mini_input="mini_eq.in"
    noshake_mini_input="mini_noshake.in"
    if ! should_skip_eq_step "Minimization" "mini.rst7"; then
        run_minimization_cuda "$mini_input" "mini.out" "mini.rst7" "mini.nc" "$INPCRD"
        if minimization_failed_for_noshake_retry "mini.out" "mini.rst7"; then
            echo "[WARN] Minimization with ntf=2, ntc=2 failed; retrying with ntf=1, ntc=1."
            archive_failed_job_files "$retry" "$log_file" mini.rst7
            rm -f "$log_file" mini.rst7 mini.nc mini.out
            write_noshake_minimization_input "$mini_input" "$noshake_mini_input"
            mini_input="$noshake_mini_input"
            run_minimization_cuda "$mini_input" "mini.out" "mini.rst7" "mini.nc" "$INPCRD"
        fi
        BATTER_ALLOW_NUMERIC_RESTART_RECOVERY=1 \
            check_sim_failure "Minimization" "$log_file" mini.rst7

        if [[ $check_sdr_minimum == 0 ]] && ! check_min_energy "mini.out" -1000; then
            echo "[WARN] CUDA minimization energy did not pass threshold; CPU Minimization 2 will validate and relax mini.rst7."
        fi
    elif [[ -f "$noshake_mini_input" ]]; then
        mini_input="$noshake_mini_input"
    fi

    if ! should_skip_eq_step "Minimization 2" "mini2.rst7"; then
        require_nonempty_file_or_attempt_fail "mini.rst7" "[ERROR] Missing mini.rst7; cannot continue to Minimization 2."
        echo "[INFO] Running CPU Minimization 2 to validate and relax the CUDA restart."
        if [[ ${SLURM_JOB_CPUS_PER_NODE:-1} -gt 1 ]]; then
            print_and_run "$MPI_LAUNCH $PMEMD_CPU_MPI_EXEC -O -i $mini_input -p $PRMTOP_MERGED -c mini.rst7 -o mini2.out -r mini2.rst7 -x mini2.nc -ref $INPCRD >> \"$log_file\" 2>&1"
        else
            print_and_run "$PMEMD_CPU_EXEC -O -i $mini_input -p $PRMTOP_MERGED -c mini.rst7 -o mini2.out -r mini2.rst7 -x mini2.nc -ref $INPCRD >> \"$log_file\" 2>&1"
        fi
        check_sim_failure "Minimization 2" "$log_file" mini2.rst7 mini.rst7 "$retry"
    fi

    if [[ $check_sdr_minimum == 1 && ! -s eqnpt_pre.rst7 ]]; then
        python amber_controls.py minimum mini2.out mini_eq.in || mark_failed_and_exit "[ERROR] SDR scaffold minimization failed before dynamics."
    fi
    if ! should_skip_eq_step "Pre equilibration" "eqnpt_pre.rst7"; then
        require_nonempty_file_or_attempt_fail "mini2.rst7" "[ERROR] Missing mini2.rst7; cannot continue to Pre equilibration."
        # Equilibration with protein and lipid restrained
        # this is to equilibrate the density of water
        # Note we are not using the GPU version here
        # because for large box size change, an error will be raised.
        if [[ ${SLURM_JOB_CPUS_PER_NODE:-1} -gt 1 ]]; then
            print_and_run "$MPI_LAUNCH $PMEMD_CPU_MPI_EXEC -O -i eqnpt0.in -p $PRMTOP_MERGED -c mini2.rst7 -o eqnpt_pre.out -r eqnpt_pre.rst7 -x eqnpt_pre.nc -ref mini2.rst7 >> \"$log_file\" 2>&1"
        else
            print_and_run "$PMEMD_CPU_EXEC -O -i eqnpt0.in -p $PRMTOP_MERGED -c mini2.rst7 -o eqnpt_pre.out -r eqnpt_pre.rst7 -x eqnpt_pre.nc -ref mini2.rst7 >> \"$log_file\" 2>&1"
        fi
        check_sim_failure "Pre equilibration" "$log_file" eqnpt_pre.rst7
    fi

    if ! should_skip_eq_step "Equilibration stage 0" "eqnpt00.rst7"; then
        require_nonempty_file_or_attempt_fail "eqnpt_pre.rst7" "[ERROR] Missing eqnpt_pre.rst7; cannot continue to Equilibration stage 0."
        print_and_run "$PMEMD_EXEC $PMEMD_GPU_FLAGS -O -i eqnpt0.in -p $PRMTOP_MERGED -c eqnpt_pre.rst7 -o eqnpt00.out -r eqnpt00.rst7 -x traj00.nc -ref eqnpt_pre.rst7 >> \"$log_file\" 2>&1"
        check_sim_failure "Equilibration stage 0" "$log_file" eqnpt00.rst7
    fi

    # Equilibration with protein restrained
    for step in {1..4}; do
        prev=$(printf "eqnpt%02d.rst7" $((step - 1)))
        curr=$(printf "eqnpt%02d" $step)
        if should_skip_eq_step "Equilibration stage $step" "${curr}.rst7"; then
            continue
        fi
        require_nonempty_file_or_attempt_fail "$prev" "[ERROR] Missing ${prev}; cannot continue to Equilibration stage $step."
        print_and_run "$PMEMD_EXEC $PMEMD_GPU_FLAGS -O -i eqnpt.in -p $PRMTOP_MERGED -c $prev -o ${curr}.out -r ${curr}.rst7 -x traj${step}.nc -ref $prev >> \"$log_file\" 2>&1"
        check_sim_failure "Equilibration stage $step" "$log_file" "${curr}.rst7" "$prev" "$retry"
    done

    if ! should_skip_eq_step "Long equilibration" "eqnpt_eq.rst7"; then
        require_nonempty_file_or_attempt_fail "eqnpt04.rst7" "[ERROR] Missing eqnpt04.rst7; cannot continue to Long equilibration."
        print_and_run "$PMEMD_EXEC $PMEMD_GPU_FLAGS -O -i eqnpt_eq.in -p $PRMTOP_MERGED -c eqnpt04.rst7 -o eqnpt_eq.out -r eqnpt_eq.rst7 -x eqnpt_eq.nc -ref eqnpt04.rst7 >> \"$log_file\" 2>&1"
        check_sim_failure "Long equilibration" "$log_file" eqnpt_eq.rst7
    fi

    # only do it if N_WINDOWS is not 1
    if [[ NWINDOWS -gt 1 ]]; then
        if ! should_skip_eq_step "Minimization for FEP" "mini.in.rst7"; then
            require_nonempty_file_or_attempt_fail "eqnpt_eq.rst7" "[ERROR] Missing eqnpt_eq.rst7; cannot continue to FEP minimization."
            fep_mini_input="mini.in"
            fep_noshake_mini_input="mini_noshake.in"
            print_and_run "$PMEMD_DPFP_EXEC $PMEMD_GPU_FLAGS -O -i $fep_mini_input -p $PRMTOP_MERGED -c eqnpt_eq.rst7 -o mini.in.out -r mini.in.rst7 -x mini.in.nc -ref eqnpt_eq.rst7 >> \"$log_file\" 2>&1"
            fep_mini_retry_reason=""
            if minimization_failed_for_noshake_retry "mini.in.out" "mini.in.rst7"; then
                fep_mini_retry_reason="constraint failure"
            elif amber_output_has_numeric_failure "mini.in.out"; then
                fep_mini_retry_reason="numeric failure"
            fi
            if [[ -n "$fep_mini_retry_reason" ]]; then
                echo "[WARN] FEP minimization with ntc=2 had a ${fep_mini_retry_reason}; retrying with ntc=1."
                archive_failed_job_files "$retry" "$log_file" mini.in.rst7
                rm -f "$log_file" mini.in.rst7 mini.in.nc mini.in.out
                write_noshake_minimization_input "$fep_mini_input" "$fep_noshake_mini_input"
                fep_mini_input="$fep_noshake_mini_input"
                print_and_run "$PMEMD_DPFP_EXEC $PMEMD_GPU_FLAGS -O -i $fep_mini_input -p $PRMTOP_MERGED -c eqnpt_eq.rst7 -o mini.in.out -r mini.in.rst7 -x mini.in.nc -ref eqnpt_eq.rst7 >> \"$log_file\" 2>&1"
            fi
            check_sim_failure "Minimization for FEP" "$log_file" mini.in.rst7
        fi
        if [[ $check_sdr_minimum == 1 && ! -s eq.rst7 ]]; then
            python amber_controls.py minimum mini.in.out mini.in || mark_failed_and_exit "[ERROR] SDR endpoint minimization failed before lambda seeding."
        fi

        seed_eq_ran=0
        if ! should_skip_eq_step "Equilibration for window seeds" "eq.rst7"; then
            require_nonempty_file_or_attempt_fail "mini.in.rst7" "[ERROR] Missing mini.in.rst7; cannot continue to window-seed equilibration."
            # run one long equilbration with dynamically changed lambda value
            print_and_run "$PMEMD_EXEC $PMEMD_GPU_FLAGS -O -i eq.in -p $PRMTOP_MERGED -c mini.in.rst7 -o eq.out -r eq.rst7 -x eq.nc -ref mini.in.rst7 >> \"$log_file\" 2>&1"
            check_sim_failure "Equilibration for window $i" "$log_file" eq.rst7
            seed_eq_ran=1
        fi

        # lambda values for EACH EQ frame
        lambda_eq_list=(LAMBDA_EQ_LIST)

        # lambda values for EACH window folder index i
        lambda_set_list=(LAMBDA_SET_LIST)

        # 1) Convert eq.nc to per-frame rst7 files: eq.rst7.1, eq.rst7.2, ...
        if [[ $overwrite -ne 0 || $seed_eq_ran -eq 1 || ($prior_failed -eq 1 && $rerun_eq_steps_after_failure -eq 1) || ! -s eq.rst7.1 ]]; then
            rm -f eq.rst7.[0-9]*
            $CPPTRAJ_EXEC -p $PRMTOP_MERGED -i /dev/stdin <<'EOF'
trajin eq.nc
trajout eq.rst7 multi restart
run
EOF
        fi
        # Find closest index in lambda_eq_list to a target lambda
        closest_index() {
        local target="$1"
        # Print "best_index best_lambda best_absdiff"
        awk -v target="$target" '
            BEGIN { best_i=0; best_d=1e99; best_l=0; }
            {
            l=$1
            d = l - target
            if (d < 0) d = -d
            if (d < best_d) { best_d=d; best_i=NR-1; best_l=l }
            }
            END { printf "%d %.10g %.10g\n", best_i, best_l, best_d }
        ' < <(printf "%s\n" "${lambda_eq_list[@]}")
        }

        # 2) For each window, pick closest EQ lambda frame and run local eq.in
        seed_dir=$(pwd)
        for ((i=0; i<NWINDOWS; i++)); do
            win_folder=$(printf "../COMPONENT%02d" "$i")
            lambda_win="${lambda_set_list[$i]}"

            read -r best_i best_l best_d < <(closest_index "$lambda_win")

            # cpptraj "multi" numbering starts at 1 => frame file index = best_i + 1
            frame=$((best_i + 1))
            src="eq.rst7.${frame}"
            init_dst="${win_folder}/eq_init.rst7"
            final_dst="${win_folder}/eq.rst7"

            if [[ ! -f "$src" ]]; then
                echo "ERROR: missing source restart $src (check eq.rst7.* generation)" >&2
                exit 1
            fi
            if should_skip_completed_step "Window equilibration for window $i" "$final_dst" "$overwrite" "$prior_failed" "$rerun_eq_steps_after_failure"; then
                continue
            fi
            mkdir -p "$win_folder"
            cp -f "$src" "$init_dst"

            printf "window %02d lambda=%s -> closest_eq_lambda=%s (diff=%s) : %s -> %s\n" \
                "$i" "$lambda_win" "$best_l" "$best_d" "$src" "$init_dst"

            cd "$win_folder" || exit 1
            require_nonempty_file_or_attempt_fail "eq.in" "[ERROR] Missing eq.in; cannot run window equilibration for window $i."
            rm -f FAILED ATTEMPT_FAILED
            archive_existing_log_file "$log_file"
            run_fe_window_equilibration \
                "Window equilibration for window $i" \
                "eq_init.rst7" \
                "$PRMTOP_MERGED" || exit 1
            cd "$seed_dir" || exit 1
        done
    fi

    print_and_run "$CPPTRAJ_EXEC -i /dev/stdin >> \"$log_file\" 2>&1 <<'EOF'
parm $PRMTOP
trajin eqnpt_eq.rst7
trajout eq_output.pdb pdb include_ep
run
EOF"

    echo "Only equilibration requested and finished."
    if [[ -s eq_output.pdb ]]; then
        if ! cleanup_fe_equilibration_artifacts "COMPONENT" "NWINDOWS" "$(pwd)"; then
            echo "[WARN] FE equilibration completed, but transient artifact cleanup was incomplete."
        fi
        echo "EQ_FINISHED" > EQ_FINISHED
        echo "[INFO] EQ_FINISHED marker written."
        echo "Job completed at $(date)"
    fi
    exit 0
fi

tmpl="mdin-template"
mdin_current="mdin-current"

if [[ ! -s $tmpl ]]; then
    echo "[ERROR] Missing or empty mdin template: $tmpl"
    exit 1
fi

if ! apply_retry_dt_reduction "$tmpl" "$retry" 0.001 "production startup"; then
    echo "[ERROR] Failed to prepare mdin template: $tmpl"
    exit 1
fi

dt_ps=$(parse_required_dt_ps "$tmpl") || { echo "[ERROR] Failed to parse dt from $tmpl"; exit 1; }
target_dt_ps=$(parse_required_target_dt_ps "$tmpl") || { echo "[ERROR] Failed to parse target_dt from $tmpl"; exit 1; }
total_steps=$(parse_total_steps "$tmpl") || { echo "[ERROR] Failed to parse total_steps from $tmpl"; exit 1; }
chunk_steps=$(scaled_nstlim_for_dt "$tmpl" "$dt_ps") || { echo "[ERROR] Failed to parse nstlim from $tmpl"; exit 1; }

# Convert target steps -> ps using the original requested dt; rerun steps use current dt.
total_ps=$(awk -v s="$total_steps" -v dt="$target_dt_ps" 'BEGIN{printf "%.6f\n", s*dt}')
chunk_ps=$(awk -v s="$chunk_steps" -v dt="$dt_ps" 'BEGIN{printf "%.6f\n", s*dt}')

# Progress is production elapsed time, not absolute Amber restart time.
production_start_marker="production-start.ps"
production_initial_rst="eq.rst7"
start_ps=$(production_start_ps "$production_start_marker" "$production_initial_rst")
select_valid_md_restart "$production_initial_rst" "$start_ps" "$retry"
rst_in="$SELECTED_MD_RESTART"
require_nonempty_file_or_attempt_fail "$rst_in" "[ERROR] Missing restart file $rst_in; cannot continue."
restart_ps=$(production_restart_ps "$rst_in")
[[ -z $restart_ps ]] && restart_ps=0
current_ps=$(production_elapsed_ps "$restart_ps" "$start_ps")
[[ -z $current_ps ]] && current_ps=0

echo "Current completed production time: ${current_ps} ps / ${total_ps} ps (restart=${restart_ps} ps, start=${start_ps} ps, dt=${dt_ps} ps)"

# Determine current segment index from existing OUT files and the selected restart.
restart_seg_idx=0
if parsed_restart_seg_idx=$(md_segment_index_from_restart "$rst_in" 2>/dev/null); then
    restart_seg_idx=$parsed_restart_seg_idx
fi
seg_idx=$(latest_md_index "md-*.out")
if [[ $seg_idx -lt 0 ]]; then
    seg_idx=0
fi
if (( restart_seg_idx > seg_idx )); then
    seg_idx=$restart_seg_idx
fi

last_rst="$rst_in"
win_00=../COMPONENT00
production_reference="${win_00}/eq.rst7"
if [[ "COMPONENT" == "y" ]] && ! grep -Fxq 'Co-alchemical ion positional restraint' "$tmpl"; then
    # A dummy-only solvent leg can follow its seed frame. Charged legs also
    # restrain an interacting ion and must use one reference across lambdas.
    production_reference="$production_initial_rst"
fi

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

    first_run=0
    if [[ "$rst_in" == "$production_initial_rst" ]]; then
        first_run=1
    fi

    out_tag=$(printf "md-%02d" $((seg_idx + 1)))
    rst_out="${out_tag}.rst7"
    cmass_file=$(printf "cmass-%02d.txt" $((seg_idx + 1)))
    echo "[INFO] Running segment $((seg_idx + 1)) -> ${out_tag}.out for ${run_steps} steps (${run_ps} ps); restart_in=$rst_in"

    write_mdin_current "$tmpl" "$run_steps" "$first_run" "$mdin_current" "$retry" "$start_ps" "$cmass_file" > "$mdin_current"

    check_production_restraint_reference "$mdin_current" "$production_reference" "." || exit 1

    # Preflight: must be able to write restart output in this directory
    : > .write_test.$$ 2>/dev/null || {
        echo "[ERROR] Cannot write in $(pwd). Check permissions/quota."
        df -h . || true
        exit 1
    }
    rm -f .write_test.$$

    print_and_run "$PMEMD_EXEC $PMEMD_GPU_FLAGS -O -i $mdin_current -p $PRMTOP_MERGED -c $rst_in -o ${out_tag}.out -r $rst_out -x ${out_tag}.nc -ref $production_reference >> \"$log_file\" 2>&1"
    check_sim_failure "MD segment $((seg_idx + 1))" "$log_file" "$rst_out" "" "$retry" "${out_tag}.out" "${out_tag}.nc" "$cmass_file"

    # Update production elapsed time from the explicit segment restart.
    restart_ps=$(production_restart_ps "$rst_out")
    [[ -z $restart_ps ]] && restart_ps=0
    current_ps=$(production_elapsed_ps "$restart_ps" "$start_ps")
    [[ -z $current_ps ]] && current_ps=0
    echo "[INFO] Updated completed production time: ${current_ps} ps / ${total_ps} ps (restart=${restart_ps} ps, start=${start_ps} ps)"

    rst_in="$rst_out"
    last_rst="$rst_out"
fi

if production_is_complete "$current_ps" "$total_ps" "$dt_ps"; then
    require_nonempty_file_or_attempt_fail "$last_rst" "[ERROR] Production is marked complete but restart $last_rst is missing."
    print_and_run "$CPPTRAJ_EXEC -i /dev/stdin >> \"$log_file\" 2>&1 <<'EOF'
parm $PRMTOP
trajin ${last_rst}
trajout output.pdb pdb include_ep
run
EOF"

    if [[ -s output.pdb ]]; then
        cleanup_finished_md_restarts
        echo "FINISHED" > FINISHED
        echo "[INFO] FINISHED marker written."
        exit 0
    fi

    mark_failed_and_exit "[ERROR] output.pdb not created or empty; marking ATTEMPT_FAILED."
fi
echo "[INFO] Not finished yet; rerun to continue."
exit 0
