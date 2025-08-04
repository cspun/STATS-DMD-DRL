POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}
INTERVAL=${5:-5}
CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents 8 --max-nb-resources 10 \
  --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  --att-norm --IL \
  --pop-size 300 --interval $INTERVAL \
  --eps-episodes 10000 --max-nb-episodes 3000000 --max-nb-episodes-warm 80000 --seed $SEED \
  --gradient-accumulate 1 --test-window 1000 --decision-pred --decision-in-state \
    --decision-predictor-lstm --decision-pred \
  --skill-pred --preference-pred --state-prediction \
  --skill-softmax \
  --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.01 --reverse-loss-weight 0.99 \
  --suffix SP_STATE_LSTM_NO_REV_SKILL_SOFTMAX-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0-SP_STATE_LSTM_NO_REV_SKILL_SOFTMAX-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&


CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents 8 --max-nb-resources 10 \
  --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  --att-norm --IL \
  --pop-size 300 --interval $INTERVAL \
  --eps-episodes 10000 --max-nb-episodes 3000000 --max-nb-episodes-warm 80000 --seed $SEED \
  --gradient-accumulate 1 --test-window 1000 --decision-pred --decision-in-state \
  --decision-predictor-lstm --decision-pred \
  --skill-pred --preference-pred\
  --skill-softmax \
  --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.01 --reverse-loss-weight 0.99 \
  --suffix SP_NO_STATE_SOFTMAX-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0-SP_NO_STATE_SOFTMAX-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&




# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 \
#     --suffix baseline_without_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0_baseline_without_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&



#   CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --allow-history \
#     --suffix baseline_with_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0_baseline_with_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&



#   CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --decision-pred \
#     --suffix decision_pred_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0_decision_pred_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&


#   CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --decision-pred --decision-in-state  \
#     --suffix decision_state_pred_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0_decision_state_pred_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&


  # CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 3000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 1 --test-window 1000 --decision-pred --decision-in-state \
  #    --decision-predictor-lstm --decision-pred --reverse \
  #   --skill-pred --preference-pred --state-prediction \
  #   --suffix SP_decision_lstm_state_prediction-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0-SP_decision_lstm_state_prediction-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&


# python train.py --exp-name Crafting_v0 --max-episode-length 30 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 40 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 200000 --max-nb-episodes-warm 80000 --seed 1389 


  # CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 3000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 1 --test-window 1000 --decision-pred --decision-in-state \
  #    --decision-predictor-lstm --decision-pred --reverse \
  #    --state-prediction \
  #   --suffix no_sp_decision_state_pred_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0-no_sp_state_decision_state_pred_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&

  # CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 1 --test-window 1000 --decision-pred --decision-in-state \
  #   --skill-pred --preference-pred --skill-pref-in-state \
  #   --suffix sp_state_decision_state_pred_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE > out/crafting_v0_sp_state_decision_state_pred_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-action_interval$INTERVAL-$DATE.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --suffix baseline_without_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL > out/crafting_v0baseline_without_history--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL.out&



# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --allow-history --suffix baseline_with_history-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL > out/crafting_v0baseline_with_history--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL.out&
  


#   nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --decision-in-state \
#     --suffix no_pref_skill_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL > out/crafting_v0_no_pref_skill_decision_state--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL.out&



#   nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --decision-in-state --decision-pred \
#     --suffix no_pref_skill_decision_state_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL > out/crafting_v0_no_pref_skill_decision_state_pred--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL.out&




#   nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval $INTERVAL \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
#     --gradient-accumulate 1 --test-window 1000 --decision-pred \
#     --suffix no_pref_skill_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL > out/crafting_v0_no_pref_skill_decision_pred--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL.out&


  # nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 1 --test-window 1000 --decision-pred --lstm-mind 0\
  #   --suffix curr_state_only_no_pref_skill_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL > out/crafting_v0_curr_state_only_no_pref_skill_decision_pred--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL.out&



  # nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 8 --test-window 1000 --decision-in-state \
  #   --preference-pred --skill-pred \
  #   --suffix with_pref_skill_decision_state-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL-accumulate8 > out/crafting_v0_with_pref_skill_decision_state--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL-accumulate8.out&



  # nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 8 --test-window 1000 --decision-in-state --decision-pred \
  #   --preference-pred --skill-pred \
  #   --suffix with_pref_skill_decision_state_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL-accumulate8 > out/crafting_v0_with_pref_skill_decision_state_pred--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL-accumulate8.out&




  # nohup python -u train.py --exp-name Crafting_v0 --max-episode-length $MAX_EPISODE_LENGTH \
  #   --max-nb-agents 8 --max-nb-resources 10 \
  #   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  #   --att-norm --IL \
  #   --pop-size 300 --interval $INTERVAL \
  #   --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed $SEED \
  #   --gradient-accumulate 8 --test-window 1000 --decision-pred \
  #   --preference-pred --skill-pred \
  #   --suffix with_pref_skill_decision_pred-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL-accumulate8 > out/crafting_v0_with_pref_skill_decision_pred--$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$INTERVAL-accumulate8.out&
