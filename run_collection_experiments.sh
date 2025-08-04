
POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}



 
 
# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 1 \
#  --suffix baseline_without_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collectionv1_baseline_without_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&



 
#  CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 1 --allow-history \
#  --suffix baseline_with_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collectionv1_baseline_with_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL --decision-pred --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 1  \
#  --suffix no_skill_pref_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_no_skill_pref_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&




# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 1  \
#  --suffix no_skill_pref_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_no_skill_pref_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&


#  CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 1  \
#  --suffix no_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_no_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&






#  CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL --decision-pred --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
#  --preference-pred --skill-pred \
#  --suffix with_skill_pref_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_with_skill_pref_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&




 CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL --decision-pred \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
 --preference-pred --skill-pred \
 --suffix with_skill_pref_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_with_skill_pref_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&



 CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
 --preference-pred --skill-pred \
 --suffix with_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_with_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&




#  CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
#  --preference-pred --skill-pred --lstm-mind 0 \
#  --suffix current-state-only-with_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_curr_state_only_no_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&




#  CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
#  --preference-pred --skill-pred --lstm-mind 0 \
#  --suffix current-state-only-with_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_curr_state_only_no_skill_pref_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&



 CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL --decision-pred --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
 --preference-pred --skill-pred \
 --suffix with_skill_pref_pred_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_with_skill_pref_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&


 CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL --decision-pred --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
 --preference-pred --skill-pred --skill-pref-in-state \
 --suffix skill_pref_pred_and_state_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_skill_pref_pred_and_state_decision_pred_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&



 CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL --decision-pred \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
 --preference-pred --skill-pred --skill-pref-in-state \
 --suffix with_skill_pref_in_state_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_with_skill_pref_in_state_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&



 CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate 8  \
 --preference-pred --skill-pred --skill-pref-in-state \
 --suffix with_skill_pref_in_state_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED > out/collection_v1_with_skill_pref_in_state_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE.out&
