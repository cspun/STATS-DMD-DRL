import os


def extract_files(dict_dirs,root,suffix):
    if not os.path.exists("numpys"):
        os.mkdir("numpys")
    np_dict = {}
    for i in dict_dirs:
        if dict_dirs[i][-4:] == '.npy':
            f = os.path.join(root,dict_dirs[i])
        else:
            f = os.path.join(root,dict_dirs[i],'records.npy')

        os.system('cp {} numpys/{}_{}.npy'.format(f,suffix,i))

d = {
'no_sp_no_rev_pret5000':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runNO_SP_skill_softmax_state_lstm-NOREV-5000-30--5000-50000-0310-60000',
'no_sp_no_rev_no_pret':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_FalsesoftmaxFalse_pref_False_sp_in_stateFalse_grad_1_runNO_SP_skill_softmax_state_lstm-NOREV-5000-30--nopret-50000-0310-60000',
'sp_no_rev_pret5000':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxTrue_pref_True_sp_in_stateFalse_grad_1_runSP_skill_softmax_state_lstm-NOREV-5000-30-1389-5000-50000-0310-60000',
'sp_no_rev_no_pret':'seed1389_nbagents4_nbres10_nbpay3_intvl1_noise0.0_il1_decision1_declstmTrue_historyFalse_decision_in_stateTrue_skill_TruesoftmaxTrue_pref_True_sp_in_stateFalse_grad_1_runSP_skill_softmax_state_lstm-NOREV-5000-30-1389-nopret-50000-0310-60000',


}

extract_files(d,'checkpoints/Collection_v3','collection_v3_truthful')


