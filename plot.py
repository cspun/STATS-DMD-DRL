import numpy as np
import pandas as pd
# import seaborn as sns

import matplotlib.pyplot as plt
import os
def smooth(scalars, weight):  # Weight between 0 and 1
    last = scalars[0]  # First value in the plot (first timestep)
    smoothed = list()
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point  # Calculate smoothed value
        smoothed.append(smoothed_val)                        # Save it
        last = smoothed_val                                  # Anchor the last smoothed value
        
    return smoothed
def gen_reward_plots(dict_dirs,typ='train',suffix='',root='checkpoints/Collection_v1',filt=None,x_lim=-1,y_lim=-1):
    np_dict = {}

    plt.figure(figsize=(10, 10))
    for i in dict_dirs:
        print(i)
        if filt and filt not in i:
                continue
        if dict_dirs[i][-4:] == '.npy':
            np_dict[i] = np.load(os.path.join(root,dict_dirs[i]),allow_pickle=True)
        else:
            np_dict[i] = np.load(os.path.join(root,dict_dirs[i],'records.npy'),allow_pickle=True)
        np_dict[i][:,0] = [i for i in range(np_dict[i].shape[0])]
        if typ == 'train':
<<<<<<< HEAD
            markers, caps, bars = plt.errorbar(np_dict[i][:,0],smooth(np_dict[i][:,3],0.5),yerr=np_dict[i][:,4],label=i,linewidth=3)
            [bar.set_alpha(0.05) for bar in bars]
            [cap.set_alpha(0.05) for cap in caps]
        else:
            markers, caps, bars = plt.errorbar(np_dict[i][:,0],smooth(np_dict[i][:,1],0.5),yerr=np_dict[i][:,2],label=i,linewidth=3)
=======
            markers, caps, bars = plt.errorbar(np_dict[i][:,0],smooth(np_dict[i][:,3],0.5),yerr=np_dict[i][:,4],label=i,linewidth=4)
            [bar.set_alpha(0.05) for bar in bars]
            [cap.set_alpha(0.05) for cap in caps]
        else:
            markers, caps, bars = plt.errorbar(np_dict[i][:,0],smooth(np_dict[i][:,1],0.5),yerr=np_dict[i][:,2],label=i,linewidth=4)
>>>>>>> 574116dd857743b0cd447b5027fbad7085a90d58
            [bar.set_alpha(0.05) for bar in bars]
            [cap.set_alpha(0.05) for cap in caps]
    
    plt.legend(fontsize=20)
    if x_lim>0:
        plt.xlim(0,x_lim)
    if y_lim>0:
        plt.ylim(0,y_lim)
    plt.xlabel('Thousand Episodes',fontsize=20)
    plt.ylabel('Reward',fontsize=20)
    # plt.ylim(0,55)
    # plt.title('{} {} rewards'.format(suffix,typ))
    plt.savefig("{}_{}.png".format(suffix,typ))
    plt.savefig("{}_{}.pdf".format(suffix,typ))



# d = {
#     'Ours-Base':'decision_baseline.npy',
# # 'SP_dec_pred_in_state_mlp_reverse_and_state':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.3_il1_decision1_decision_lstmFalse_historyFalse_decision_in_stateTrue_skill_True_pref_True_skillpref_in_stateFalse_grad_accumulate_1_runSP_dec_pred_in_state_mlp_reverse_and_state-300-20-1389-GRAD1-0306-3',
# #  'SP_dec_pred_in_state_mlp_reverse_only':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.3_il1_decision1_decision_lstmFalse_historyFalse_decision_in_stateTrue_skill_True_pref_True_skillpref_in_stateFalse_grad_accumulate_1_runSP_dec_pred_in_state_mlp_reverse_only-300-20-1389-GRAD1-0306-3',
# 'SkillPref+CuriousityLSTM':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.3_il1_decision1_decision_lstmTrue_historyFalse_decision_in_stateTrue_skill_True_pref_True_skillpref_in_stateFalse_grad_accumulate_1_runSP_dec_pred_in_state_lstm_reverse_and_state--300-20-1389-GRAD1-0306-3',
# # 'SP_dec_pred_in_state_lstm_reverse_only':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.3_il1_decision1_decision_lstmTrue_historyFalse_decision_in_stateTrue_skill_True_pref_True_skillpref_in_stateFalse_grad_accumulate_1_runSP_dec_pred_in_state_lstm_reverse_only--300-20-1389-GRAD1-0306-3'
# }

# d = {

# 'base_wo_history':"seed1389_nbagents4_nbres10_nbpay4_intvl1_noise0.3_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_history--300-50-1389-GRAD1-0308-2",
# 'base_w_history':"seed1389_nbagents4_nbres10_nbpay4_intvl1_noise0.3_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_with_history--300-50-1389-GRAD1-0308-2",
# 'decision_only_mlp':"seed1389_nbagents4_nbres10_nbpay4_intvl1_noise0.3_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_mlp--300-50-1389-GRAD1-0308-2",
# 'decision_only_lstm':"seed1389_nbagents4_nbres10_nbpay4_intvl1_noise0.3_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm--300-50-1389-GRAD1-0308-2",
# 'NO_SP_skill_softmax_state_lstm':"seed1389_nbagents4_nbres10_nbpay4_intvl1_noise0.3_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runNO_SP_skill_softmax_state_lstm--300-50-1389-GRAD1-0308-2",
# 'SP_skill_softmax_state_lstm':"seed1389_nbagents4_nbres10_nbpay4_intvl1_noise0.3_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxTrue_pref_True_sp_in_stateFalse_grad_1_runSP_skill_softmax_state_lstm--300-50-1389-GRAD1-0308-2"
# }
# d = {
# 'SP_skill_softmax_state_lstm':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxTrue_pref_True_sp_in_stateFalse_grad_1_runSP_skill_softmax_state_lstm--500-30-1389-GRAD1-0309',
# 'NO_SP_skill_softmax_state_lstm':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runNO_SP_skill_softmax_state_lstm--500-30-1389-GRAD1-0309',
#  'decision_only_mlp':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_mlp--500-30-1389-GRAD1-0309'   ,
# 'base_w_hist':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_with_history--500-30-1389-GRAD1-0309',
# 'base_wo_hist':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_history--500-30-1389-GRAD1-0309'


# }


# d = {'No_SP_No_pretrain':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runNO_SP_skill_softmax_state_lstmtruth-1000-30--0-5000-0310-20000',
# # 'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runNO_SP_skill_softmax_state_lstmtruth-1000-30--no_pret-5000-0310-20000'
# 'SP_no_pretrain':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runSP_skill_softmax_state_lstmtruth-1000-30--0-5000-0310-20000',
# 'Base_wo_hist':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.3_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_without_historytruth-1000-30-1389',
# 'Base_w_hist':'seed1389_nbagents4_nbres10_nbpay2_intvl1_noise0.3_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_with_history-truth1000-30-1389'}
# # gen_reward_plots(d,'train','Collection V1')
# # gen_reward_plots(d,'test','Collection V1')
# d = {
# 'base_wo_hist':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-3000-30-1389-no_pret-20000-0314-30000',
# 'base_w_hist':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-3000-30-1389-no_pret-20000-0314-30000',
# 'decision_only_lstm':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm-3000-30-1389-no_pret-20000-0314-30000',
# 'skill_pref_state':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateFalse_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runSP_state_lstm-3000-30-1389-no_pret-20000-0314-30000'
# }

# d = {


# 'base_wo_hist':'seed1389_nbagents8_nbres10_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-30-1389-no_pret-20000-0317-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres10_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-30-1389-no_pret-20000-0317-80000',
# 'decision_only':'seed1389_nbagents8_nbres10_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm-10000-30-1389-no_pret-20000-0317-80000',
# 'all':'seed1389_nbagents8_nbres10_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateFalse_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runSP_state_lstm-10000-30-1389-no_pret-20000-0317-80000'
# }
# gen_rewarting V4 Non-truthful mar18','checkpoints/Crafting_v4')d_plots(d,'train','Crafting V4 Non-truthful mar18','checkpoints/Crafting_v4')
# gen_reward_plots(d,'test','Craf

# d = {
# 'no_hist_no_il':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-30-1389-no_pret-20000-0324_setting2-80000',
# 'no_hist':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-30-1389-no_pret-20000-0324_setting2-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-30-1389-no_pret-20000-0324_setting2-80000',
# 'state_no_decision_pred':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il1_decision0_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runstate_nodecpred-10000-30-1389-no_pret-20000-0324_setting2-80000',
# 'state_rev_no_decision_pred':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il1_decision0_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runstaterev_nodecpred-10000-30-1389-no_pret-20000-0324_setting2-80000',
# 'decision_no_lstm':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm-10000-30-1389-no_pret-20000-0324_setting2-80000',
# 'state':'seed1389_nbagents8_nbres10_nbpay3_intvl5_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runstate_only-10000-30-1389-no_pret-20000-0324_setting2-80000'

# }

# d = {
# 'no_hist_no_il':'seed1389_nbagents8_nbres10_nbpay4_intvl2_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'base_wo_hist':'seed1389_nbagents8_nbres10_nbpay4_intvl2_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres10_nbpay4_intvl2_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'decision_only_mlp':'seed1389_nbagents8_nbres10_nbpay4_intvl2_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_mlp-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'state_mlp_dec_mlp':'seed1389_nbagents8_nbres10_nbpay4_intvl2_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_state_mlp_decision_mlp-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'dec_only_lstm':'seed1389_nbagents8_nbres10_nbpay4_intvl2_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm-10000-32-1389-no_pret-20000-0329newenc-80000',

# }


# d = {


# 'no_hist_no_il':'seed1389_nbagents8_nbres30_nbpay3_intvl2_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'base_wo_hist':'seed1389_nbagents8_nbres30_nbpay3_intvl2_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres30_nbpay3_intvl2_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'dec_mlp':'seed1389_nbagents8_nbres30_nbpay3_intvl2_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_mlp-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'sp_state_mlp':'seed1389_nbagents8_nbres30_nbpay3_intvl2_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_state_mlp_decision_mlp-10000-32-1389-no_pret-20000-0329newenc-80000',
# 'dec_lstm':'seed1389_nbagents8_nbres30_nbpay3_intvl2_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm-10000-32-1389-no_pret-20000-0329newenc-80000',
# }

# d = {

# 'base':'seed1389_nbagents8_nbres30_nbpay3_intvl3_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-33-1389-no_pret-5000-0330newenc-80000',
# 'base_w_il':'seed1389_nbagents8_nbres30_nbpay3_intvl3_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-33-1389-no_pret-5000-0330newenc-80000',
# 'basse_hist':'seed1389_nbagents8_nbres30_nbpay3_intvl3_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-33-1389-no_pret-5000-0330newenc-80000',
# 'dec_mlp':'seed1389_nbagents8_nbres30_nbpay3_intvl3_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_mlp-10000-33-1389-no_pret-5000-0330newenc-80000',
# 'dec_state':'seed1389_nbagents8_nbres30_nbpay3_intvl3_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_state_mlp_decision_mlp-10000-33-1389-no_pret-5000-0330newenc-80000',
# 'dec_lstm':'seed1389_nbagents8_nbres30_nbpay3_intvl3_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundecision_only_lstm-10000-33-1389-no_pret-5000-0330newenc-80000',
# }

# d = {
# 'full_mlp':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runfull_mlp-10000-30-1389-no_pret-5000-0330adj_step-80000',
# 'sp_only_mlp':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_curiosity_mlp-10000-30-1389-no_pret-5000-0330adj_step-80000',
# 'dec_mlp':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundec_mlp-10000-30-1389-no_pret-5000-0330adj_step-80000',
# 'dec_lstm':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_curiosity_lstm-10000-30-1389-no_pret-5000-0330adj_step-80000',
# 'full_lstm':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runfull_lstm-10000-30-1389-no_pret-5000-0330adj_step-80000',
# 'sp_lstm':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_curiosity_lstm-10000-30-1389-no_pret-5000-0330adj_step-80000',
# 'base_noil':'seed1389_nbagents4_nbres50_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_no_il-10000-30-1389-0330adj_step-0-5000-80000',
# 'base_hist':'seed1389_nbagents4_nbres50_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_hist-10000-30-1389-0330adj_step-0-5000-80000',
# }

# d = {


# 'dec_mlp':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundec_mlp-10000-30-1389-no_pret-5000-0330adj_loss-0',
# 'full_mlp':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runfull_mlp-10000-30-1389-no_pret-5000-0330adj_loss-0',
# 'no_curiosity_mlp':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmFalse_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_curiosity_mlp-10000-30-1389-no_pret-5000-0330adj_loss-0',
# 'dec_lstm':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_rundec_lstm-10000-30-1389-no_pret-5000-0330adj_loss-0',
# 'full_lstm':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runfull_lstm-10000-30-1389-no_pret-5000-0330adj_loss-0',
# 'no_curiosity_lstm':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_curiosity_lstm-10000-30-1389-no_pret-5000-0330adj_loss-0',
# 'base_oracle':'seed1389_nbagents4_nbres50_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_oracle-10000-30-1389-0330adj_loss-0-5000-0',
# 'base_no_il':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_no_il-10000-30-1389-0330adj_step-0-5000-80000',
# 'base_hist':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_hist-10000-30-1389-0330adj_step-0-5000-80000',
# }

# d = {
# 'base':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-30-1389-no_pret-10000-0402-80000',
# 'base_wo_hist':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'no_sp_lstm':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-30-1389-no_pret-10000-0402-80000',
# 'no_sp_sr1':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-30-1389-no_pret-10000-0402-80000',
# # 'sp_sr_1':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-30-1389-no_pret-10000-0402-80000',
# }

# d = {
# 'base':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-30-1389-no_pret-10000-0402-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'base_wo_hist':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'no_sp_lstm':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm-10000-30-1389-no_pret-10000-0402-80000',
# 'no_sp_sr':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr-10000-30-1389-no_pret-10000-0402-80000',
# # 'base':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_sp_lstm-10000-30-1389-no_pret-10000-0402-80000
# # 'base':'seed1389_nbagents8_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_sp_sr-10000-30-1389-no_pret-10000-0402-80000
# }

<<<<<<< HEAD
# d = {'base':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-30-1389-no_pret-10000-0402-80000',
# 'base_w_hist':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'base_wo_hist':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'no_sp_lstm':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-30-1389-no_pret-10000-0402-80000',
# 'no_sp_sr':'seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-30-1389-no_pret-10000-0402-80000',}
# # seed1389_nbagents8_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxFalse_pref_True_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-30-1389-no_pret-10000-0402-80000

# d = {
=======
d = {
'Markov':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_markov-10000-30-1389-0408for0402-0-5000-0',
'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_no_il-10000-30-1389-0402-0-5000-0',
'Baseline w IL':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_w_il-10000-30-1389-0411_nontruth-0-5000-0',
'Hidden Info Disclosed':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_oracle-rerun-10000-30-1389-0402-0-5000-0',
'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_hist-10000-30-1389-0402-0-5000-0',
'Ours(wo SR Exploration)':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm-10000-30-1389-no_pret-5000-0402-0',
'Ours(w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm_sr-10000-30-1389-no_pret-5000-0402-0',
}
>>>>>>> 574116dd857743b0cd447b5027fbad7085a90d58


# 'base':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-30-1389-no_pret-10000-0402-80000',
# 'base_w_il':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'base_w_hist':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-30-1389-no_pret-10000-0402-80000',
# 'lstm':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-30-1389-no_pret-10000-0402-80000',
# 'sr':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-30-1389-no_pret-10000-0402-80000',
# }

<<<<<<< HEAD
# d = {
# 'base':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-60-1389-no_pret-30000-0403_lite1-80000',
# 'base_w_il':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-60-1389-no_pret-30000-0403_lite1-80000',
# # 'base_hist':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-60-1389-no_pret-30000-0403_lite1-80000',
# 'lstm':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-60-1389-no_pret-30000-0403_lite1-80000',
# 'sr1':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-60-1389-no_pret-30000-0403_lite1-80000',
# 'sr2':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr2-10000-60-1389-no_pret-30000-0403_lite1-80000',
=======
# gen_reward_plots(d,'train','Collection-v1-0402-2','checkpoints/Collection_v1',x_lim=150)
# gen_reward_plots(d,'test','Collection-v1-0402-2','checkpoints/Collection_v1',x_lim=150)


# d = {

# 'Markov':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_markov-10000-30-1389-0413_truth-0-5000-0
# 'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_hist-10000-30-1389-0413_truth-0-5000-0
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_w_il-10000-30-1389-0411_nontruth-0-5000-0
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_w_il-10000-30-1389-0413_truth-0-5000-0
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_oracle-rerun-10000-30-1389-0413_truth-0-5000-0
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr1-10000-30-1389-no_pret-5000-0413_truth-0
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth_nospr-10000-30-1389-no_pret-5000-0413_truth-0
>>>>>>> 574116dd857743b0cd447b5027fbad7085a90d58
# }

# d2 ={
# 'base':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-35-1389-no_pret-30000-0403_lite1-80000',
# 'base_il':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-35-1389-no_pret-30000-0403_lite1-80000',
# # 'base_hist':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-35-1389-no_pret-30000-0403_lite1-80000',
# # 'lstm':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-35-1389-no_pret-30000-0403_lite1-80000',
# 'lstm_sr':'seed1389_nbagents4_nbres20_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr1-10000-35-1389-no_pret-30000-0403_lite1-80000',
# }
# d = {
# 'base':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-40-1389-no_pret-30000-0406_lite1-80000',
# 'base_il':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-40-1389-no_pret-30000-0406_lite1-80000',
# 'base_hist':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-40-1389-no_pret-30000-0406_lite1-80000',
# 'lstm':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-40-1389-no_pret-30000-0406_lite1-80000',
# 'sr1':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr1-10000-40-1389-no_pret-30000-0406_lite1-80000',
# 'sr2':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr2-10000-40-1389-no_pret-30000-0406_lite1-80000',
# }

d = {
<<<<<<< HEAD
'Transparent Agents':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_oracle-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Baseline':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Baseline with IL':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Trackable Identity':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Ours (wo SR Exploration)':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Ours (w SR Exploration)':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr1-10000-40-1389-no_pret-30000-0407_lite1-80000',
# 'sr2':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr2-10000-40-1389-no_pret-30000-0407_lite1-80000',
# 'sr3':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr3-10000-40-1389-no_pret-30000-0407_lite1-80000'
}

# # gen_reward_plots(d,'train','crafting2-0403','checkpoints/Crafting_v2')
# # gen_reward_plots(d,'test','crafting2-0403','checkpoints/Crafting_v2')
# # gen_reward_plots(d2,'train','craftingLite-0403','checkpoints/CraftingLite')
# # gen_reward_plots(d2,'test','craftingLite-0403','checkpoints/CraftingLite')
# # gen_reward_plots(d,'train','craftingLite1-0403','checkpoints/CraftingLite_v1')
# # gen_reward_plots(d,'test','craftingLite1-0403','checkpoints/CraftingLite_v1')

gen_reward_plots(d,'train','craftingLite1-0407','checkpoints/CraftingLite_v1')
gen_reward_plots(d,'test','craftingLite1-0407','checkpoints/CraftingLite_v1')



d = {

'Oracle':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runoracle-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Baseline':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist_no_il-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Base_w_IL':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_wo_hist-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Trackable Identity':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbaseline_w_hist-10000-40-1389-no_pret-30000-0407_lite1-80000',
'No Rev':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp-lstm-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Rev1':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr1-10000-40-1389-no_pret-30000-0407_lite1-80000',
'Rev2':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr2-10000-40-1389-no_pret-30000-0407_lite1-80000',
'SRO1':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr01-10000-40-1389-no_pret-30000-0407_lite1-80000',
'SR01DECAY001':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr01d001-10000-40-1389-no_pret-30000-0407_lite1-80000',
'SR01DECAY002':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr01d002-10000-40-1389-no_pret-30000-0407_lite1-80000',
'SR02DECAY005':'seed1389_nbagents12_nbres30_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_sr02d005-10000-40-1389-no_pret-30000-0407_lite1-80000',
}

gen_reward_plots(d,'train','craftingLite2-0411','checkpoints/CraftingLite_v2',x_lim=230)
gen_reward_plots(d,'test','craftingLite2-0411','checkpoints/CraftingLite_v2',x_lim=230)
=======
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_no_il-10000-30-1389-0402-0-10000-20000',
# 'Baseline w IL':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_w_il-10000-30-1389-0408-0-10000-20000',
# 'Hidden Info Disclosed':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runrerunbase_oracle-10000-30-1389-0402-0-10000-20000',
# 'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runrerunbase_hist-10000-30-1389-0402-0-10000-20000',
# 'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_hist-10000-30-1389-0402-0-10000-20000',
# 'Transparent Agents':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_oracle-rerun-10000-30-1389-0402-0-10000-20000',
'Ours(wo SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm-10000-30-1389-no_pret-10000-0402-20000',
# 'Ours(w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm_sr-10000-30-1389-no_pret-10000-0402-20000',
# 'Baseline':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runrerunbase_no_il-10000-30-1389-0402-0-10000-20000',
'Ours (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runlstm_no_rev_sr-10000-30-1389-no_pret-10000-0402-20000',
'sr005d001 (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_rev005d001-10000-30-1389-no_pret-10000-0415_truth-20000',
'sr01decay002 (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_rev01decay002-10000-30-1389-no_pret-10000-0415_truth-20000',
'sr005dloss005':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runsr005dloss005-10000-30-1389-no_pret-10000-0415_truth-20000',
'no_rev_sr005':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runlstm_no_rev_sr_005-10000-30-1389-no_pret-10000-0415_truth-20000',
# seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_rev005d001-10000-30-1389-no_pret-10000-0415_truth-20000
# seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_rev01decay002-10000-30-1389-no_pret-10000-0415_truth-20000
'w_rev_sr005d001':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr005d001-10000-30-1389-no_pret-10000-0415_truth-20000',
'w_revsr01d002':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_sr01decay002-10000-30-1389-no_pret-10000-0415_truth-20000',
# seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runsr005dloss005-10000-30-1389-no_pret-10000-0415_truth-20000

# 'Ours(No Reverse) SR2':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runlstm_no_rev_sr2-10000-30-1389-no_pret-10000-0402-20000',
}

# seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runrerunbase_no_il-10000-30-1389-0402-0-10000-20000
# seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runrerunbase_hist-10000-30-1389-0402-0-10000-20000
# seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runrerunbase_oracle-10000-30-1389-0402-0-10000-20000
gen_reward_plots(d,'train','Collection-v3-0402','checkpoints/Collection_v3',y_lim=70)
gen_reward_plots(d,'test','Collection-v3-0402','checkpoints/Collection_v3',y_lim=70)

d = {
'Markov':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_markov-10000-30-1389-0408-0-10000-20000',
'Baseline':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_no_il-10000-30-1389-0408-0-10000-20000',
'Hidden Info Disclosed':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_oracle-rerun-10000-30-1389-0408-0-10000-20000',
'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_hist-10000-30-1389-0408-0-10000-20000',
'Baseline w IL':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_il_rerun-10000-30-1389-0408-0-10000-20000',
# 'lstm':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm-10000-30-1389-no_pret-10000-0408-20000',
# 'sr':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_sp_lstm_sr-10000-30-1389-no_pret-10000-0408-20000',
'Ours (wo SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_lstm-10000-30-1389-no_pret-10000-0408-20000',
'Ours (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_lstm_sr1-10000-30-1389-no_pret-10000-0408-20000',
# 'sr2_no_rev':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_lstm_sr2-10000-30-1389-no_pret-10000-0408-20000',
}
# gen_reward_plots(d,'train','Collection-v4-0408','checkpoints/Collection_v4',x_lim=150,y_lim=95)
# gen_reward_plots(d,'test','Collection-v4-0408','checkpoints/Collection_v4',x_lim=150,y_lim=95)


d = {'Markov':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_markov-10000-30-1389-0411_nontruth-0-10000-20000',
'Baseline':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_no_il-10000-30-1389-0411_nontruth-0-10000-20000',
'Baseline w IL':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_il_rerun-10000-30-1389-0411_nontruth-0-10000-20000',
'Hidden Info Disclosed':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_oracle-10000-30-1389-0411_nontruth-0-10000-20000',
'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_hist-10000-30-1389-0411_nontruth-0-10000-20000',
'Ours (wo SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_lstm-10000-30-1389-no_pret-10000-0411_nontruth-20000',
# 'Ours (w SR - 1)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_lstm_sr1-10000-30-1389-no_pret-10000-0411_nontruth-20000',
'Ours (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay4_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runno_spr_lstm_sr2-10000-30-1389-no_pret-10000-0411_nontruth-20000',}

# gen_reward_plots(d,'train','Collection-v4-0411-non-truth','checkpoints/Collection_v4',x_lim=140,y_lim=95)
# gen_reward_plots(d,'test','Collection-v4-0411-non-truth','checkpoints/Collection_v4',x_lim=140,y_lim=95)



d = {
'Markov':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_markov-10000-30-1389-0413_truth-0-5000-0',
'Baseline':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_w_il-10000-30-1389-0413_truth-0-5000-0',
'Baseline w IL':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyFalse_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runbase_w_il-10000-30-1389-0411_nontruth-0-5000-0',
'Hidden Info Disclosed':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_oracle-rerun-10000-30-1389-0413_truth-0-5000-0',
'Trackable Identity':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il0_decision0_declstmFalse_historyTrue_decision_in_stateFalse_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth-base_hist-10000-30-1389-0413_truth-0-5000-0',
'Ours (wo SR Exploration)':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruth_nospr-10000-30-1389-no_pret-5000-0413_truth-0',
'Ours (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr1-10000-30-1389-no_pret-5000-0413_truth-0',
'Ours (w SR Exploration)2':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr0_1-10000-30-1389-no_pret-5000-0415_truth-0',
'Ours (w SR Exploration)3':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr01d001-10000-30-1389-no_pret-5000-0415_truth-0',
'Ours (w SR Exploration)4':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr0_2-10000-30-1389-no_pret-5000-0415_truth-0',
'Ours (w SR Exploration)5':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr02d001-10000-30-1389-no_pret-5000-0415_truth-0',
'Ours (w SR Exploration)':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr0_1-10000-30-1389-no_pret-5000-0415_truth-0',
'no_spr_sr_0_2':'seed1389_nbagents4_nbres40_nbpay2_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runtruthful_no_spr_sr0_2-10000-30-1389-no_pret-5000-0415_truth-0'
}

gen_reward_plots(d,'train','Collection-v1-0413-truth','checkpoints/Collection_v1')
gen_reward_plots(d,'test','Collection-v1-0413-truth','checkpoints/Collection_v1')

>>>>>>> 574116dd857743b0cd447b5027fbad7085a90d58
