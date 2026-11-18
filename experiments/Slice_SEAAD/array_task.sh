# Sourced by the Slurm scripts: array task 0..20 -> (seed, train fraction).
#   task = 7 * seed_index + fraction_index;  seeds 42 43 44;  train 10 20 30 40 50 60 70 %
SEEDS=(42 43 44)
TRAIN_PCT=(10 20 30 40 50 60 70)
TASK=${SLURM_ARRAY_TASK_ID:-0}
SEED=${SEEDS[$((TASK / 7))]}
PCT=${TRAIN_PCT[$((TASK % 7))]}
TRAIN_FRACTION=$("${PYTHON_BIN:-python}" -c "print(round($PCT / 100, 2))")
TEST_FRACTION=$("${PYTHON_BIN:-python}" -c "print(round(1 - $PCT / 100, 2))")
echo "array task $TASK -> seed $SEED, train $PCT % (test fraction $TEST_FRACTION)"
