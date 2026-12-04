#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -t 1-0
#SBATCH -c 12
#SBATCH -o ./Out/slurm-%j.out
#SBATCH --mail-type=END
#SBATCH --mail-user=keir.mcculloch@student.manchester.ac.uk

echo "# ---------- BATCH RECIEPT ---------- #"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Submit Time: $(date)"
echo "Node: $(hostname)"
echo "User: $USER"
echo "Partition: $SLURM_JOB_PARTITION"
echo "GPUs: $SLURM_GPUS"
echo "Working Directory: $(pwd)"
echo "# ----------------------------------- #"
echo ""

# WARNING: To run the python scripts on a specific github version, go to your github directory terminal (ClassificationMinimal/HepSetReg)
# Then run " COMMIT=$(git rev-parse HEAD) " to set the version to run from to the current commit
# NB. You can replace head with the branch name if the version you want to run from in not currently selected
# Then " git worktree add ~/scratch/hepsetreg_$COMMIT $COMMIT " to create a worktree on that version
# Paste the datasets from the real HepSetReg into the worktree
# Finally run " echo $COMMIT " and copy the output
# Then go to your slurm terminal
# Run " COMMIT= " and then paste the output from before
# Then run " sbatch --export=WORKTREE=$HOME/scratch/hepsetreg_$COMMIT class_mttmp_vary_config.sh " to execute this script on the specified github version

# NOTE: Any output files will be in this worktree and NOT the main HepSetReg folder - need to be moved

# Array of config files to use
CONFIGS=(
    "mvs_top_multi.yaml"
    "mvs_top_multi.yaml"
    "mvs_top_e.yaml"
)

# Array of corresponding run names
NAMES=(
    "mvs_top_multi"
    "mvs_top_multi_more_epochs"
    "mvs_top_e_more_epochs"
)

EPOCH_VALUES=(
    50
    100
    100
)

# Loop through configs (and also names)
for i in "${!CONFIGS[@]}"
do
    cd "$WORKTREE" #Run from the specified version (see above)

    # Set current config file and run name
    CONFIG_FILE="${CONFIGS[$i]}"
    RUN_NAME="${NAMES[$i]}"
    EPOCHS="${EPOCH_VALUES[$i]}"

    #Start time of training
    TRAINING_START=$(date +%s)

    uv run python -m hepsetreg.runs.run_classification --train --config "configs/${CONFIG_FILE}" "run_name=${RUN_NAME}" "max_epochs=${EPOCHS}"

    #End time of training
    TRAINING_END=$(date +%s)

    #Total time to train the model (for log)
    TRAINING_TIME=$((TRAINING_END - TRAINING_START))

    CHECKPOINT_DIR="tb_logs/event_classification/${RUN_NAME}/checkpoints"
    CHECKPOINT_FILE=$(ls -1 "$CHECKPOINT_DIR"/*.ckpt | sort -V | tail -n 1)

    #Number of epochs (for log)
    NUM_EPOCHS=$(basename "$CHECKPOINT_FILE" | grep -oP 'epoch=\K\d+')
    ((NUM_EPOCHS++))

    STATS_FILE="${RUN_NAME}/stats.pt"

    OUTPUT_FILE="ttbar-2L-inference_${RUN_NAME}.parquet"

    uv run python -m hepsetreg.runs.run_classification --predict --config "configs/${CONFIG_FILE}" "checkpoint=${CHECKPOINT_FILE}" "stats=tb_logs/event_classification/${STATS_FILE}" "output=${OUTPUT_FILE}" "run_name=${RUN_NAME}"

    cp /mnt/iusers01/fse-ugpgt01/phy01/n88471km/MyCodeHepSetReg/pli_class_cont_bins.py ~/scratch/Scripts/

    cd ~/scratch
    source ~/.venv/bin/activate

    python -u Scripts/pli_class_cont_bins.py --directory "${WORKTREE}/" --input_file "${WORKTREE}/${OUTPUT_FILE}" --plot_stem "Plots/HepSetReg Plots/${RUN_NAME}_performance_plot" \
        --run_name "${RUN_NAME}" --log_file "Logs/HepSetReg Logs/${RUN_NAME}_log.txt" --config_file "$CONFIG_FILE" --training_time "$TRAINING_TIME" \
        --num_epochs "$NUM_EPOCHS" --stats_file "${WORKTREE}/tb_logs/event_classification/${STATS_FILE}"
done