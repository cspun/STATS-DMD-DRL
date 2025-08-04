# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 100 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000 > out/collection_nohist.out&




# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 100 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000 --allow-history> out/collection_withhist.out&




# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 100 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000 --suffix examine_il_perf0209 > out/collection_nohist_il_test.out&

# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm \
#  --pop-size 100 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000 --suffix no_hist_no_il > out/collection_nohist_no_il_test.out&



# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 100 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000 --allow-history --suffix examine_il_perf0209 > out/collection_withhist_il_test.out&



# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 300 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 > out/crafting_no_hist.out&

# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 300 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --allow-history > out/crafting_allow_hist.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 300 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --test-window 1000 --suffix no_hist_no_il > out/crafting_no_hist_no_il.out&






# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 300 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --test-window 1000 --suffix run_with_decision_pred_300len --decision-pred > out/crafting_il_decision.out&

# python -u train.py --exp-name Collection_v1 --max-episode-length 300 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 100 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix run_with_decision_pred_300len --decision-pred > out/collection1_il_decision.out&



# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_decision_pred_n_emb_300len \
#  --decision-in-state --decision-pred > out/collection_V1_100_decision_pred_and_emb.out&


# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_decision_pred_100len \
#  --decision-pred > out/collection_V1_100_decision_pred_and_emb.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_no_decision_pred_100len  > out/collection_V1_100_decision_pred_and_emb.out&



# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_decision_pred_n_emb_300len \
#  --decision-in-state > out/collection_V1_100_decision_emb.out&






# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_decision_pred_n_emb_300len \
#  --decision-in-state --decision-pred > out/collection_V1_100_decision_pred_and_emb.out&


# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_decision_pred_100len \
#  --decision-pred > out/collection_V1_100_decision_pred_and_emb.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_no_decision_pred_100len  > out/collection_V1_100_decision_pred_and_emb.out&



# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0216run_with_decision_pred_n_emb_300len \
#  --decision-in-state > out/collection_V1_100_decision_emb.out&



# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 4 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --test-window 1000 --test-window 1000  --suffix 0221_il_no_decision_len100 > out/crafting_no_hist_with_il.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 4 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --test-window 1000 --test-window 1000  --suffix 0221_with_decision_emb --decision-in-state > out/crafting_decision_emb.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 4 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --test-window 1000 --test-window 1000  --suffix 0221_with_decision_emb_and_pred --decision-in-state --decision-pred > out/crafting_decision_emb_and_pred.out&



# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 4 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 300 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 --test-window 1000 --test-window 1000  --suffix 0221_with_decision_pred  --decision-pred > out/crafting_decision_pred.out&




#  python train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix testtesttest \
#  --decision-in-state --decision-pred --preference-pred --skill-pred



# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0221run_with_decision_pred_n_emb_100len_modified \
#  --decision-in-state --decision-pred > out/collection_V1_100_decision_pred_and_emb_0221.out&


# nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --suffix 0221run_with_decision_pred_100len_modified \
#  --decision-pred > out/collection_V1_100_decision_pred_no_emb_0221.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 8 --suffix exp0223_all_in_place\
#  --decision-in-state --decision-pred --preference-pred --skill-pred > out/0223_all_on_accumulate8.out&


#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 --suffix decision_pred_and_in_state\
#  --decision-in-state --decision-pred > out/0223_decision_pred_and_state_no_pref_skill.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 --suffix decision_pred_and_in_state\
#  --decision-pred > out/0223_decision_pred_no_state_no_pref_skill.out&




#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 8 --suffix exp0223_all_in_place\
#  --decision-in-state --decision-pred --preference-pred --skill-pred > out/0223_all_on_accumulate8.out&


#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 --suffix decision_pred_and_in_state\
#  --decision-in-state --decision-pred > out/0223_decision_pred_and_state_no_pref_skill.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 --suffix decision_pred_and_in_state\
#  --decision-pred > out/0223_decision_pred_no_state_no_pref_skill.out&









# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 \
#     --gradient-accumulate 1 --test-window 1000 --decision-in-state --decision-pred --suffix crafting_decision_state_and_pred_no_pref_no_skill0223 > out/crafting_decision_state_and_pred_no_pref_no_skill.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 \
#     --gradient-accumulate 1 --test-window 1000 --decision-pred --suffix crafting_decision_no_state_only_pred_no_pref_no_skill0223 > out/crafting_decision_no_state_only_pred_no_pref_no_skill.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 \
#     --gradient-accumulate 1 --test-window 1000 --decision-in-state --suffix crafting_decision_in_state_no_pred_no_pref_no_skill0223 > out/crafting_decision_in_state_no_pred_no_pref_no_skill0223.out&


# nohup python -u train.py --exp-name Crafting_v0 --max-episode-length 100 \
#     --max-nb-agents 8 --max-nb-resources 10 \
#     --nb-resource-types 8 --nb-agent-types 4 --nb-pay-types 3 \
#     --att-norm --IL \
#     --pop-size 100 --interval 10 \
#     --eps-episodes 10000 --max-nb-episodes 2000000 --max-nb-episodes-warm 80000 --seed 1389 \
#     --gradient-accumulate 8 --test-window 1000 --decision-in-state --decision-pred --suffix crafting_decision_in_state_and_pred_pref_skill_pred_0223 > out/crafting_decision_in_state_and_pred_pref_skill_pred_0223.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 20 --suffix exp0223_all_in_place_accumulate_20\
#  --decision-in-state --decision-pred --preference-pred --skill-pred > out/0223_all_on_accumulate20.out&


#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 50 --suffix exp0223_all_in_place_accumulate_50\
#  --decision-in-state --decision-pred --preference-pred --skill-pred > out/0223_all_on_accumulate50.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 --suffix baseline_with_history \
#  --allow-history > out/collectionv1_baseline_with_history.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 100 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 \
#  --suffix baseline_without_history > out/collectionv1_baseline_without_history.out&



#  nohup python -u train.py --exp-name Collection_v1 --max-episode-length 20 \
#  --max-nb-agents 4 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL --decision-pred \
#  --pop-size 300 --interval 1 \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 \
#  --suffix test > out/test_timecost.out&




# python train.py --exp-name Collection_v3 --max-episode-length 20 \
#  --max-nb-agents 3 --max-nb-resources 10 \
#  --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types 2 \
#  --att-norm --IL --state-prediction \
#  --pop-size 300 --interval 1 \
#  --skill-pred --preference-pred \
#  --eps-episodes 5000 --max-nb-episodes 250000 --seed 1389 --noise 0.3 --test-window 1000  --gradient-accumulate 1 \
#  --suffix test --preference-pred --skill-pred --skill-pref-in-state --decision-pred --decision-predictor-lstm --reverse --skill-softmax



CUDA_VISIBLE_DEVICES=3  python -u train.py --exp-name Collection_v4 --max-episode-length $MAX_EPISODE_LENGTH \
 --max-nb-agents 4 --max-nb-resources 40 \
 --nb-resource-types 4 --nb-agent-types 4 --nb-pay-types $NB_PAY_TYPES \
 --att-norm --IL  --decision-in-state \
 --pop-size $POP_SIZE --interval $INTERVAL \
 --eps-episodes $EXPLORATION_EPISODE  --max-nb-episodes 500000 --seed $SEED --test-window 1000  --gradient-accumulate 1  \
 --decision-pred \
 --decision-predictor-lstm \
 --max-nb-episodes-warm $WARMUP_EPISODE \
 --offer-comparison-encoding --in-episode-success-history \
 --successor-explore --successor-loss-weight 0.1 \
--skill-loss-weight 0.05 --preference-loss-weight 0.05 --decision-loss-weight 0.1 --state-loss-weight 0.1 --reverse-loss-weight 0.05 \
 --suffix no_sp_sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-no_pret-$EXPLORATION_EPISODE-$DATE-$WARMUP_EPISODE > out/collect4-no_sp_sr01-$POP_SIZE-$MAX_EPISODE_LENGTH-$SEED-$DATE-no_pret-$EXPLORATION_EPISODE-$WARMUP_EPISODE-$INTERVAL.out&
