POP_SIZE=${1:-300}
MAX_EPISODE_LENGTH=${2:-100}
SEED=${3:-1389}
DATE=${4:-0227}
INTERVAL=${5:-1}
NB_PAY_TYPES=${6:-3}
ENCODER_ONLY_EPISODE=${7:-10000}
EXPLORATION_EPISODE=${8:-20000}
WARMUP_EPISODE=${9:-50000}

# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --truthful-reporting \
#  --eps-episodes $EXPLORATION_EPISODE --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --suffix rerunbase_no_il-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE > out/Collection_v3-rerunbase_no_il-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&

# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm \
#  --allow-history \
#   --truthful-reporting \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --suffix rerunbase_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE > out/Collection_v3-rerunbase_hist-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --include-type \
#  --eps-episodes $EXPLORATION_EPISODE --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --allow-history \
#   --truthful-reporting \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --suffix rerunbase_oracle-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE > out/Collection_v3-rerunbase_oracle-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred --reverse \
# --skill-pred --preference-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix full_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect1-full_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&

# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred --reverse \
# --skill-pred --preference-pred \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix full_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect1-full_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#   --decision-predictor-lstm \
# --skill-pred --preference-pred \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix no_curiosity_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect1-no_curiosity_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
# --skill-pred --preference-pred \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix no_curiosity_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect1-no_curiosity_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix dec_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect1-dec_mlp-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v1 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred --decision-predictor-lstm\
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix dec_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect1-dec_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred --reverse \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.1 \
#  --suffix no_sp_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-no_sp_lstm-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred --reverse \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix no_sp_lstm_sr-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-no_sp_lstm_sr-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix lstm_no_rev_sr-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-lstm_no_rev_sr-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.1 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix lstm_no_rev_sr2-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-lstm_no_rev_sr2-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&





# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --truthful-reporting \
#  --eps-episodes $EXPLORATION_EPISODE --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --suffix base_w_il-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE > out/Collection_v3-base_w_il-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --mind-lstm 0 \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --truthful-reporting \
#  --eps-episodes $EXPLORATION_EPISODE --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#  --suffix base_markov-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE > out/Collection_v3-base_markov-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-$ENCODER_ONLY_EPISODE-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&

# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix lstm_no_rev_sr_005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-lstm_no_rev_sr_005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
#  --sr-decay 0.01 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix no_spr_rev005d001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-no_spr_rev005d001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



# CUDA_VISIBLE_DEVICES=2 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.1 \
#  --sr-decay 0.02 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix no_spr_rev01decay002-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-no_spr_rev01decay002-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.05 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix sr005dloss005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-sr005dloss005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&








# CUDA_VISIBLE_DEVICES=3 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#  --reverse \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
#  --sr-decay 0.01 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix no_sp_sr005d001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-no_sp_sr005d001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



# CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#   --reverse \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.1 \
#  --sr-decay 0.02 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix no_sp_sr01decay002-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-no_sp_sr01decay002-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


# CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
#  --max-nb-agents 4 --max-nb-resources 40 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
#  --att-norm --IL  --decision-in-state \
#  --pop-size $POP_SIZE --interval $INTERVAL \
#  --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
#  --decision-pred \
#   --reverse \
#  --decision-predictor-lstm \
#  --max-nb-episodes-warm $WARMUP_EPISODE \
#   --truthful-reporting \
#  --offer-comparison-encoding --in-episode-success-history \
#  --successor-explore --successor-loss-weight 0.05 \
# --skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.05 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
#  --suffix sr005dloss005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-sr005dloss005-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&



CUDA_VISIBLE_DEVICES=0 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 40 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval $INTERVAL \
 --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
 --decision-pred \
  --reverse \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
  --truthful-reporting \
 --offer-comparison-encoding --in-episode-success-history \
 --successor-explore --successor-loss-weight 0.1 \
--skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 \
 --suffix sr01r001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-sr01r001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&


CUDA_VISIBLE_DEVICES=1 nohup python -u train.py --exp-name Collection_v3 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 40 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval $INTERVAL \
 --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
 --decision-pred \
  --reverse \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
  --truthful-reporting \
 --offer-comparison-encoding --in-episode-success-history \
 --successor-explore --successor-loss-weight 0.05 \
--skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.01 \
 --suffix sr005r001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/Collection_v3-sr005r001-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&
