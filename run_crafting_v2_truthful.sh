POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}
INTERVAL=${5:-1}
NB_PAY_TYPES=${6:-3}
ENCODER_ONLY_EPISODE=${7:-10000}
EXPLORATION_EPISODE=${8:-20000}
WARMUP_EPISODE=${9:-50000}




CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Crafting_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents 8 --max-nb-resources 10 \
  --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --decision-predictor-lstm --decision-pred \
  --skill-pred --preference-pred --state-prediction \
  --max-nb-episodes-warm $WARMUP_EPISODE \
  --truthful-reporting \
  --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
  --suffix truthful_SP_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/crafting2-truthful_SP_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Crafting_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents 8 --max-nb-resources 10 \
  --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --decision-predictor-lstm --decision-pred \
  --max-nb-episodes-warm $WARMUP_EPISODE \
    --truthful-reporting \
  --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
  --suffix truthful_decision_only_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/crafting2-truthful_decision_only_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Crafting_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents 8 --max-nb-resources 10 \
  --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --max-nb-episodes-warm $WARMUP_EPISODE \
    --truthful-reporting \
  --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
  --suffix truthful_baseline_wo_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/crafting2-truthful_baseline_wo_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Crafting_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents 8 --max-nb-resources 10 \
  --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --max-nb-episodes-warm $WARMUP_EPISODE \
  --allow-history \
    --truthful-reporting \
  --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
  --suffix truthful_baseline_w_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/crafting2-truthful_baseline_w_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

