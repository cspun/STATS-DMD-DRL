POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}
INTERVAL=${5:-1}
NB_PAY_TYPES=${6:-3}
ENCODER_ONLY_EPISODE=${7:-10000}
EXPLORATION_EPISODE=${8:-20000}
WARMUP_EPISODE=${9:-50000}
NUM_AGENTS=${10:-8}



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Crafting_v6 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents 8 --max-nb-resources 10 \
#   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --decision-predictor-lstm --decision-pred \
#   --skill-pred --preference-pred --state-prediction \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix SP_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Crafting_v6-SP_state_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Crafting_v6 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents 8 --max-nb-resources 10 \
#   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --decision-predictor-lstm --decision-pred \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix decision_only_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Crafting_v6-decision_only_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Crafting_v6 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents 8 --max-nb-resources 10 \
#   --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --decision-predictor-lstm --decision-pred \
#   --state-prediction \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix state_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Crafting_v6-state_only-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix baseline_wo_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-baseline_wo_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --allow-history \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix baseline_w_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-baseline_w_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&






# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix baseline_wo_hist_no_il-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-baseline_wo_hist_no_il-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred --reverse \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 \
#  --suffix no_sp-lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_sp-lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred  \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.2 \
#  --suffix no_spr_sr1-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr_sr1-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&


# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.5 \
#  --suffix no_spr_sr2-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr_sr2-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm \
#   --lstm-mind 0 \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix markov-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-markov-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm \
#   --include-type \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --skill-loss-weight 0.1 --preference-loss-weight 0.1 --decision-loss-weight 0.1 --state-loss-weight 0.9 --reverse-loss-weight 0.1 \
#   --suffix oracle-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-oracle-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.1 \
#  --suffix no_spr_sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr_sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&


# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore \
#  --sr-decay 0.01 \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.1 \
#  --suffix no_spr_sr01d001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr_sr01d001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore \
#  --sr-decay 0.02 \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.1 \
#  --suffix no_spr_sr01d002-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr_sr01d002-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&


# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
#   --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
#   --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#   --att-norm --IL \
#   --pop-size $POP_SIZE --interval $INTERVAL \
#   --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#   --max-nb-episodes-warm $WARMUP_EPISODE \
#   --decision-in-state \
#   --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore \
#  --sr-decay 0.05 \
#  --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.2 \
#  --suffix no_spr_sr02d005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr_sr02d005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
  --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --max-nb-episodes-warm $WARMUP_EPISODE \
  --decision-in-state \
  --decision-pred \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
 --offer-comparison-encoding --in-episode-success-history \
 --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 \
 --suffix no_spr-lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-no_spr-lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
  --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --max-nb-episodes-warm $WARMUP_EPISODE \
  --decision-in-state \
  --decision-pred \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
 --offer-comparison-encoding --in-episode-success-history \
 --successor-explore --reverse \
 --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.1 \
 --suffix rev001sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-rev001sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&



CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
  --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --max-nb-episodes-warm $WARMUP_EPISODE \
  --decision-in-state \
  --decision-pred \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
 --offer-comparison-encoding --in-episode-success-history \
 --successor-explore --reverse \
 --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 --successor-loss-weight 0.1 \
 --suffix rev005sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-rev005sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&


CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name CraftingLite_v2 --max-episode-length $MAX_EPISODE_LENGTH \
  --max-nb-agents $NUM_AGENTS --max-nb-resources 30 \
  --nb-resource-types 6 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
  --att-norm --IL \
  --pop-size $POP_SIZE --interval $INTERVAL \
  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
  --max-nb-episodes-warm $WARMUP_EPISODE \
  --decision-in-state \
  --decision-pred \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
 --offer-comparison-encoding --in-episode-success-history \
 --successor-explore --reverse \
 --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 --successor-loss-weight 0.05 \
 --suffix rev001sr005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/CraftingLite_v2-rev001sr005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE.out&

