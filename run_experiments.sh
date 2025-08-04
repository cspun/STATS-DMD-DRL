POP_SIZE=500
MAX_EPISODE_LENGTH=20
SEED=1389
DATE=0425

# bash run_collection_experiments.sh $POP_SIZE $MAX_EPISODE_LENGTH $SEED $DATE
# CUDA_VISIBLE_DEVICES=1 bash run_crafting_experiments.sh $POP_SIZE $MAX_EPISODE_LENGTH $SEED 5 $DATE
# CUDA_VISIBLE_DEVICES=1 bash run_crafting_experiments.sh $POP_SIZE $MAX_EPISODE_LENGTH $SEED 10 $DATE

# bash collection_with_skill_pref.sh $POP_SIZE $MAX_EPISODE_LENGTH $SEED $DATE 1


# bash collection_with_skill_pref.sh $POP_SIZE $MAX_EPISODE_LENGTH $SEED $DATE 64

# bash collection_state_pred.sh $POP_SIZE $MAX_EPISODE_LENGTH $SEED $DATE 1
# bash run_collection_v3_truthful.sh 5000 30 $SEED $DATE 3 4 0 20000 80000

# bash run_collection_v1_truthful.sh 1000 30 $SEED $DATE 1 3 0 5000 20000
# bash run_crafting_v6.sh 10000 30 $SEED $DATE 1 3 0 20000 80000
# bash run_crafting_v4.sh 10000 30 $SEED $DATE 1 3 0 20000 80000

# bash run_crafting_experiments.sh 300 50 $SEED $DATE 10
# bash run_collection_v3_truthful.sh 10000 30 $SEED $DATE 1 4 0 10000 20000
# bash run_collection_v1_truthful.sh 10000 30 $SEED $DATE 1 2 0 5000 0
bash run_collection_v4_non.sh 10000 30 $SEED $DATE 1 4 0 10000 20000
# bash run_collection_v4_truthful.sh 10000 30 $SEED $DATE 1 4 0 10000 20000
# bash run_collection_v1.sh 10000 30 $SEED $DATE 1 2 0 5000 0

# bash run_collection_v1.sh 10000 30 $SEED $DATE 1 2 0 5000 0
# bash run_crafting_lite2.sh 10000 40 $SEED $DATE 1 4 0 30000 80000 12

# bash run_collection_v4_non.sh 10000 30 $SEED $DATE 1 4 0 10000 20000
# bash run_collection_v3_truthful.sh 10000 30 $SEED $DATE 1 4 0 10000 20000
