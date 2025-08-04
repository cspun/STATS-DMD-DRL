POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}
GRADIENT_ACCUMULATE=${5:-8}


# No Skill-pref prediction

# lstm




CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --decision-predictor-lstm --decision-pred \
 --suffix NO_SKILL_PREF_decision_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NO_SKILL_PREF_decision_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --decision-pred \
#  --skill-pred --preference-pred --skill-pref-in-state \
#  --suffix SP_PRED_IN_STATE_decision_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_PRED_IN_STATE_decision_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --decision-pred \
#  --skill-pred --preference-pred \
#  --suffix SP_PRED_decision_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_PRED_decision_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-pred \
#  --skill-pred --preference-pred --skill-pref-in-state \
#  --suffix SP_PRED_IN_STATE_decision_pred_state_decision_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_PRED_IN_STATE_decision_pred_state_decision_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-pred \
#  --skill-pred --preference-pred \
#  --suffix SP_PRED_decision_pred_state_decision_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_PRED_decision_pred_state_decision_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&



# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-pred \
#  --skill-pred --preference-pred --skill-pref-in-state \
#  --suffix SP_PRED_IN_STATE_decision_state_no_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_PRED_IN_STATE_decision_state_no_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-pred \
#  --skill-pred --preference-pred \
#  --suffix SP_PRED_decision_state_no_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_PRED_decision_state_no_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred --skill-pref-in-state \
#  --suffix spd_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_spd_statee-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred --skill-pref-in-state \
#  --suffix spd_pred_and_in_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_spd_pred_and_in_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred --skill-pref-in-state --decision-predictor-lstm\
#  --suffix spd_pred_and_in_state-lstm-pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_spd_pred_and_in_state-lstm-pred_$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred --skill-pref-in-state \
#  --suffix spd_pred-sp-in-state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_spd_pred-sp-in-state--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred  --skill-pref-in-state --lstm-mind 0 \
#  --suffix spd_pred-sp-in-state_curr_state_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_spd_pred-sp-in-state_curr_state_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred \
#  --suffix no_sp_state_decision_in_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1-no_sp_state_decision_in_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred \
#  --suffix no_sp_decision_pred_in_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1-no_sp_decision_pred_in_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred  \
#  --suffix no_sp_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_no_sp_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&





# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred  --decision-predictor-lstm \
#  --suffix no_sp_lstm_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_no_sp_lstm_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&




# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-pred \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --preference-pred --skill-pred  --lstm-mind 0 \
#  --suffix no_sp_curr_state_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE > out/collection_v1_no_sp_no_sp_curr_state_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&
