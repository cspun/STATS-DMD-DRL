POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}
GRADIENT_ACCUMULATE=${5:-1}


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --state-prediction \
#  --suffix NOSP_state_pred_dec_instate_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NO_SKILL_PREF_state_pred_decisioninstate_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --state-prediction --decision-pred \
#  --suffix NOSP_state_pred_dec_pred_in_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NOSP_state_pred_dec_pred_in_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
# --state-prediction --decision-pred \
#  --suffix NOSP_state_pred_dec_pred_in_state_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NOSP_state_pred_dec_pred_in_state_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --state-prediction --decision-pred --reverse \
#  --suffix NOSP_state_pred_dec_pred_in_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NOSP_state_pred_dec_pred_in_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
# --state-prediction --decision-pred --reverse \
#  --suffix NOSP_state_pred_dec_pred_in_state_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NOSP_state_pred_dec_pred_in_state_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

            # parser.add_argument('--skill-loss-weight',type=int,default=1)
            # parser.add_argument('--preference-loss-weight',type=int,default=1)
            # parser.add_argument('--decision-loss-weight',type=int,default=1)
            # parser.add_argument('--state-loss-weight',type=int,default=1)
            # parser.add_argument('--reverse-loss-weight',type=int,default=1)
CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 4 \
 --att-norm --IL \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --allow-history \
 --suffix baseline_with_history--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/collect3-baseline_with_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 4 \
 --att-norm --IL \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --suffix baseline_wo_history--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/collect3-baseline_wo_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&



CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 4 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --decision-predictor-lstm --decision-pred --reverse \
--skill-pred --preference-pred --state-prediction \
--skill-softmax \
--skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
 --suffix SP_skill_softmax_state_lstm--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/collect3-SP_skill_softmax_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 4 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --decision-predictor-lstm --decision-pred --reverse \
 --state-prediction \
--skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
 --suffix NO_SP_skill_softmax_state_lstm--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/collect3-NO_SP_skill_softmax_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 4 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --decision-predictor-lstm --decision-pred \
--skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
 --suffix decision_only_lstm--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/decision_only_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 4 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --decision-pred \
 --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
 --suffix decision_only_mlp--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/decision_only_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&



# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-pred --reverse --state-prediction \
#  --skill-pred --preference-pred \
#  --suffix SP_dec_pred_in_state_mlp_reverse_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_dec_pred_in_state_mlp_reverse_and_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --decision-pred --reverse \
#   --skill-pred --preference-pred \
#  --suffix SP_dec_pred_in_state_lstm_reverse_only--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_dec_pred_in_state_lstm_reverse_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&

CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 10 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval 1 \
 --eps-episodes 5000 --max-nb-episodes 300000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
 --decision-pred --reverse \
 --skill-pred --preference-pred \
 --suffix SP_dec_pred_in_state_mlp_reverse_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/SP_dec_pred_in_state_mlp_reverse_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&





# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --state-prediction \
#  --suffix NOSP_NOIL_state_pred_dec_instate_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NO_SKILL_PREF_NO_IL_state_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm  --decision-in-state \
#  --pop-size $POP_SIZE --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed $SEED --noise 0.3 --test-window 1000  --gradient-accumulate $GRADIENT_ACCUMULATE  \
#  --decision-predictor-lstm --state-prediction \
#  --suffix NO_SKILL_PREF_NO_IL_state_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-GRAD$GRADIENT_ACCUMULATE-$DATE > out/NO_SKILL_PREF_NO_IL_state_pred_state_decision_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-GRAD$GRADIENT_ACCUMULATE.out&
