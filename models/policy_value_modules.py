# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

import torch

from torch import nn
import torch.nn.functional as F

from .state_modules import *
from .fusion_modules import *
from .mind_modules import *
from utils.utils import weights_init


class PolicyNet2(torch.nn.Module):
    """
    policy net for both policies
    """
    def __init__(self, input_dim, latent_dim, goal_dim, resource_dim, activation='softmax'):
        super(PolicyNet2, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.goal_dim = goal_dim
        self.resource_dim = resource_dim
        self.activation = activation

        self.fc = nn.Linear(input_dim, latent_dim)
        self.actor_goal = nn.Linear(latent_dim, goal_dim)
        self.actor_resource = nn.Linear(latent_dim, resource_dim)

        self.apply(weights_init)


    def forward(self, x):
        x = F.relu(self.fc(x))
        x_goal = self.actor_goal(x)
        policy_goal = F.softmax(x_goal, dim=-1)
        x_resource = self.actor_resource(x)
        policy_resource = F.softmax(x_resource, dim=-1)
        return policy_goal, policy_resource


class HistEncoder(torch.nn.Module):
    """
    Encoding an agent's history
    """
    def __init__(self, state_dim, reward_dim, action_size,
                 nb_channels=64, latent_dim=128, hist_dim=128, lstm=True):
        super(HistEncoder, self).__init__()
        self.state_dim = state_dim
        self.reward_dim = reward_dim
        self.action_size = action_size
        self.nb_channels = nb_channels
        self.latent_dim = latent_dim
        self.hist_dim = hist_dim
        self.lstm = lstm

        self.state_action_reward = StateActionRewardEncoder(state_dim, action_size, reward_dim, nb_channels, latent_dim)
        self.mind_tracker = MindTracker(latent_dim, hist_dim, lstm)


    def forward(self, received_reward_2d, cur_state, action_2d, hidden_state=None):
        cur_state_action_reward_feat = self.state_action_reward(cur_state, action_2d, received_reward_2d)
        hist_mind, hidden_state = self.mind_tracker(cur_state_action_reward_feat, hidden_state)

        return hist_mind, hidden_state


class WorkerStatsEncoder(torch.nn.Module):
    """
    Encoding worker agent stats
    """
    def __init__(self, stats_dim, hist_dim=128):
        super(WorkerStatsEncoder, self).__init__()
        self.stats_dim = stats_dim
        self.hist_dim = hist_dim

        self.fc = nn.Linear(stats_dim, hist_dim)


    def forward(self, stats):
        x = F.relu(self.fc(stats))
        return x


class MindPolicyPredHist(torch.nn.Module):
    """
    individual agent policy prediction based on mind modeling and history
    """
    def __init__(self, state_dim, reward_dim, action_size, goal_dim,
                 nb_channels=64, latent_dim=128, mind_dim=128, hist_dim=128, lstm=True,
                 fusion='att', att_norm=False, pooling='sum', activation='linear',allow_history=False,\
                 decision_in_state=False,in_episode_success_history=False,skill_pref_in_state=False,commit_dim=0,decision_encoder=None):
        super(MindPolicyPredHist, self).__init__()
        self.state_dim = state_dim        
        self.reward_dim = reward_dim
        self.action_size = action_size
        self.goal_dim = goal_dim
        self.nb_channels = nb_channels
        self.latent_dim = latent_dim
        self.mind_dim = mind_dim
        self.lstm = lstm
        self.fusion = fusion
        self.att_norm = att_norm
        self.pooling = pooling
        self.activation = activation
        self.allow_history = allow_history
        self.decision_in_state = decision_in_state
        self.skill_pref_in_state = skill_pref_in_state
        self.in_episode_success_history = in_episode_success_history
        # self.commit_dim = commit_dim
        self.state = StateEncoder(state_dim, nb_channels, latent_dim)
        self.state_action_reward = StateActionRewardEncoder(state_dim, action_size, reward_dim, nb_channels, latent_dim)
        self.mind_tracker_dim = latent_dim
        if decision_in_state:
            if decision_encoder == None:
                self.decision_encoder = ContractingEncoder(reward_dim,latent_dim*2,latent_dim)
                self.decision_type = 'default'
                
            else:
                self.decision_encoder = decision_encoder
                self.decision_type = 'compare'
            self.mind_tracker_dim += latent_dim
        if in_episode_success_history:
            self.success_encoding = nn.Linear(reward_dim,latent_dim)
            self.mind_tracker_dim += latent_dim
        if self.skill_pref_in_state:
            self.mind_tracker_dim += goal_dim*2
        self.mind_tracker = MindTracker(self.mind_tracker_dim, mind_dim, lstm)

        if self.allow_history:
            self.mind_hist_cat_fusion = nn.Linear(mind_dim + hist_dim, mind_dim)

        self.policy_pred = nn.Linear(mind_dim, action_size)
        # self.acceptance_pred = nn.Linear(mind_dim,2)


    def forward(self, prev_action_2d, prev_rewards,prev_acceptance,received_reward_2d, cur_state, hist_mind,hidden_state,success_history,preference_pred,skill_pred):
        cur_state_action_reward_feat = self.state_action_reward(cur_state, prev_action_2d, received_reward_2d)
        if self.in_episode_success_history:
            in_epi_encoding = self.success_encoding(success_history)
            cur_state_action_reward_feat = torch.cat([cur_state_action_reward_feat,in_epi_encoding],dim=-1)
        if self.decision_in_state and self.skill_pref_in_state:
            # if decision_type == 'default':
            inputs = torch.cat([prev_rewards,prev_acceptance],dim=1)
            # print(inputs.size())
            decision_emb = self.decision_encoder(inputs)
            comb_features = torch.cat([cur_state_action_reward_feat,decision_emb,preference_pred,skill_pred],dim=-1)
            mind,hidden_state = self.mind_tracker(comb_features, hidden_state)
        elif self.decision_in_state and not self.skill_pref_in_state:
            # if decision_type == 'default':
            inputs = torch.cat([prev_rewards,prev_acceptance],dim=1)
            # print(inputs.size())
            decision_emb = self.decision_encoder(inputs)
            comb_features = torch.cat([cur_state_action_reward_feat,decision_emb],dim=-1)
            
            mind,hidden_state = self.mind_tracker(comb_features, hidden_state)
        elif self.skill_pref_in_state and not self.decision_in_state:
            comb_features = torch.cat([cur_state_action_reward_feat,preference_pred,skill_pred],dim=-1)
            mind,hidden_state = self.mind_tracker(comb_features, hidden_state)
        else:
            comb_features = cur_state_action_reward_feat
            mind, hidden_state = self.mind_tracker(cur_state_action_reward_feat, hidden_state) #hidden_state is the prev-mind
        if self.allow_history:
            fused_mind = F.relu(self.mind_hist_cat_fusion(torch.cat([hist_mind, mind], -1)))
        else:
            fused_mind = mind
        pred_policy = F.log_softmax(self.policy_pred(fused_mind), -1)
        return mind, pred_policy, hidden_state,comb_features


class Critic(torch.nn.Module):
    """centralized critic"""
    def __init__(self, context_dim=128):
        super(Critic, self).__init__()
        self.context_dim = context_dim
        self.critic_linear = nn.Linear(context_dim, 1)

        self.apply(weights_init)

    def forward(self, context):
        value = self.critic_linear(context)
        return value


class CriticVGVC(torch.nn.Module):
    """centralized critic V_G & V_C"""
    def __init__(self, context_dim, goal_dim, pay_dim):
        super(CriticVGVC, self).__init__()
        self.context_dim = context_dim
        self.goal_dim = goal_dim
        self.pay_dim = pay_dim

        self.critic_linear = nn.Linear(context_dim, goal_dim)
        self.critic_pay_linear = nn.Linear(context_dim, pay_dim)

        self.apply(weights_init)

    def forward(self, context):
        value = self.critic_linear(context)
        value_pay = self.critic_pay_linear(context)
        return value, value_pay


class ActorCriticFusionVGVCHist(torch.nn.Module):
    """full model"""
    def __init__(self, state_dim, goal_dim, resource_dim,
                 latent_dim=128, mind_dim=128, hist_dim=128, nb_channels=32,
                 fusion='att', att_norm=False, pooling='sum',
                 policy_activation='softmax',allow_history=False,offer_comparison=False):
        super(ActorCriticFusionVGVCHist, self).__init__()
        self.state_dim = state_dim
        self.goal_dim = goal_dim
        self.resource_dim = resource_dim
        self.latent_dim = latent_dim
        self.mind_dim = mind_dim
        
        self.nb_channels = nb_channels
        self.fusion = fusion
        self.att_norm = att_norm
        self.pooling = pooling
        self.policy_activation=policy_activation
        self.allow_history = allow_history
        self.offer_comparison = offer_comparison
        self.hist_dim = hist_dim if self.allow_history else 0
        if fusion == 'att':
            self.state_encoder = StateEncoder(state_dim, nb_channels, latent_dim)
            if self.allow_history:
                self.state_mind_fusion = FusionAtt(mind_dim + hist_dim, latent_dim, normalized=att_norm)
            elif self.offer_comparison:
                self.state_mind_fusion = FusionAtt(mind_dim + latent_dim, latent_dim, normalized=att_norm)

            else:
                self.state_mind_fusion = FusionAtt(mind_dim , latent_dim, normalized=att_norm)
        else:
            if self.allow_history:
                self.state_mind_fusion = StateMindEncoder(state_dim, mind_dim + hist_dim, latent_dim, nb_channels)
            elif self.offer_comparison:
                self.state_mind_fusion = StateMindEncoder(state_dim, mind_dim+latent_dim, latent_dim, nb_channels)
            else:
                self.state_mind_fusion = StateMindEncoder(state_dim, mind_dim, latent_dim, nb_channels)
        self.mind_context = Context(latent_dim, latent_dim, pooling)
        self.actor = PolicyNet2(latent_dim * 2, latent_dim, goal_dim, resource_dim, policy_activation)
        self.critic = CriticVGVC(latent_dim, goal_dim, resource_dim)


    def forward(self, cur_states, minds, hist_minds,encoded_offers_var=None):
        if self.offer_comparison:
            encoded_offers = [encoded_offers_var[i].view(1,-1) for i in range(encoded_offers_var.size(0))]
            # print(encoded_offers)
        # print(minds)
        if self.fusion == 'att':
            if self.allow_history:
                state_minds = [self.state_mind_fusion(self.state_encoder(state), torch.cat([mind, hist_mind], -1)) 
                                for state, mind, hist_mind in zip(cur_states, minds, hist_minds)]
            elif self.offer_comparison:
                state_minds = [self.state_mind_fusion(self.state_encoder(state), torch.cat([mind,encoded_offer],-1)) 
                                for state, mind,encoded_offer in zip(cur_states, minds,encoded_offers)]
            else:
                state_minds = [self.state_mind_fusion(self.state_encoder(state), mind) 
                                for state, mind in zip(cur_states, minds)]
        else:
            state_minds = [self.state_mind_fusion(state, mind) for state, mind in zip(cur_states, minds)]
        context_all = self.mind_context(state_minds)
        context_state_minds = torch.cat([torch.cat([context_all, state_mind], -1) for state_mind in state_minds])
        policies_goal, policies_resource = self.actor(context_state_minds)
        values, values_pay = self.critic(context_all)
        return policies_goal, policies_resource, values, values_pay


class ActorCriticFusionHist(torch.nn.Module):
    """w/o SR"""
    def __init__(self, state_dim, goal_dim, resource_dim,
                 latent_dim=128, mind_dim=128, hist_dim=128, nb_channels=32, 
                 fusion='att', att_norm=False, pooling='sum',
                 policy_activation='softmax',allow_history=False):
        super(ActorCriticFusionHist, self).__init__()
        self.state_dim = state_dim
        self.goal_dim = goal_dim
        self.resource_dim = resource_dim
        self.latent_dim = latent_dim
        self.mind_dim = mind_dim
        
        self.nb_channels = nb_channels
        self.fusion = fusion
        self.att_norm = att_norm
        self.pooling = pooling
        self.policy_activation=policy_activation
        self.allow_history = allow_history
        self.hist_dim = hist_dim if allow_history else 0
        if fusion == 'att':
            self.state_encoder = StateEncoder(state_dim, nb_channels, latent_dim)
            self.state_mind_fusion = FusionAtt(mind_dim + self.hist_dim, latent_dim, normalized=att_norm)
        else:
            self.state_mind_fusion = StateMindEncoder(state_dim, mind_dim + hist_dim, latent_dim, nb_channels)
        self.mind_context = Context(latent_dim, latent_dim, pooling)
        self.actor = PolicyNet2(latent_dim * 2, latent_dim, goal_dim, resource_dim, policy_activation)
        self.critic = Critic(latent_dim)


    def forward(self, cur_states, minds, hist_minds):
        if self.fusion == 'att':
            state_minds = [self.state_mind_fusion(self.state_encoder(state), torch.cat([mind, hist_mind], -1)) 
                            for state, mind, hist_mind in zip(cur_states, minds, hist_minds)]
        else:
            state_minds = [self.state_mind_fusion(state, mind) for state, mind in zip(cur_states, minds)]
        context_all = self.mind_context(state_minds)
        context_state_minds = torch.cat([torch.cat([context_all, state_mind], -1) for state_mind in state_minds])
        policies_goal, policies_resource = self.actor(context_state_minds, hidden_goal, hidden_resource)
        values = self.critic(context_all)
        return policies_goal, policies_resource, values


class DecisionPredictor(torch.nn.Module):
    def __init__(self,offer_encoder,mind_dim,payment_emb_dim,hidden_dim):
        super(DecisionPredictor, self).__init__()
        # print(num_goals*num_payments+1)
        self.mind_dim = mind_dim
        self.payment_emb_dim = payment_emb_dim
        self.hidden_dim = hidden_dim
        self.payment_emb = offer_encoder
        self.l1 = nn.Linear(payment_emb_dim+mind_dim,hidden_dim)
        self.l2 = nn.Linear(hidden_dim,hidden_dim//2)
        self.output = nn.Linear(hidden_dim//2,3)
    def forward(self,mind,payment,hidden=None):
        pmt_emb = self.payment_emb(payment)
        inputs = torch.cat([mind,pmt_emb],dim=-1)
        x = F.relu(self.l1(inputs))
        x = F.relu(self.l2(x))
        logits = F.log_softmax(self.output(x))
        return logits,None

class LSTMDecisionPredictor(torch.nn.Module):
    def __init__(self,offer_encoder,mind_dim,payment_emb_dim,hidden_dim):
        super(LSTMDecisionPredictor, self).__init__()
        # print(num_goals*num_payments+1)
        self.mind_dim = mind_dim
        self.payment_emb_dim = payment_emb_dim
        self.hidden_dim = hidden_dim
        self.payment_emb = offer_encoder
        self.lstm = nn.LSTMCell(payment_emb_dim+mind_dim,payment_emb_dim+mind_dim)
        # print(self.lstm)
        self.output = nn.Linear(payment_emb_dim+mind_dim,3)

    def forward(self,mind,payment,hidden):
        # print(inputs.size())
        # x,(hidden,cell) = self.rnn(inputs)
        # print(x)
        pmt_emb = self.payment_emb(payment)
        inputs = torch.cat([mind,pmt_emb],dim=-1)
        (hx,cx) = self.lstm(inputs,hidden)
        x = F.log_softmax(self.output(hx))
        
        return x, (hx,cx)

    def init_weights(self,module):
        for name, param in module.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)


class LSTMTypePredictor(torch.nn.Module):
    def __init__(self,offer_encoder,mind_dim,payment_emb_dim,hidden_dim):
        super(LSTMTypePredictor, self).__init__()
        # print(num_goals*num_payments+1)
        self.mind_dim = mind_dim
        self.payment_emb_dim = payment_emb_dim
        self.hidden_dim = hidden_dim
        self.payment_emb = offer_encoder
        self.lstm = nn.LSTMCell(payment_emb_dim+mind_dim,mind_dim)
        # print(self.lstm)
        # self.output = nn.Linear(payment_emb_dim+mind_dim,2)

    def forward(self,mind,payment,hidden):
        # print(inputs.size())
        # x,(hidden,cell) = self.rnn(inputs)
        # print(x)
        pmt_emb = self.payment_emb(payment)
        inputs = torch.cat([mind,pmt_emb],dim=-1)
        (hx,cx) = self.lstm(inputs,hidden)
        # x = F.log_softmax(self.output(hx))
        
        return hx, (hx,cx)

    def init_weights(self,module):
        for name, param in module.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)


class MLPTypePredictor(torch.nn.Module):
    def __init__(self,offer_encoder,mind_dim,payment_emb_dim,hidden_dim):
        super(MLPTypePredictor, self).__init__()
        # print(num_goals*num_payments+1)
        self.mind_dim = mind_dim
        self.payment_emb_dim = payment_emb_dim
        self.hidden_dim = hidden_dim
        self.payment_emb = offer_encoder
        self.fc1 = nn.Linear(payment_emb_dim+mind_dim,mind_dim*2)
        self.fc2 = nn.Linear(mind_dim*2,mind_dim*2)
        self.output = nn.Linear(mind_dim*2,mind_dim)
        # print(self.lstm)
        # self.output = nn.Linear(payment_emb_dim+mind_dim,2)

    def forward(self,mind,payment,hidden):
        # print(inputs.size())
        # x,(hidden,cell) = self.rnn(inputs)
        # print(x)
        pmt_emb = self.payment_emb(payment)
        inputs = torch.cat([mind,pmt_emb],dim=-1)
        x = F.relu(self.fc1(inputs))
        x = F.relu(self.fc2(x))
        output = self.output(x)
        # x = F.log_softmax(self.output(hx))
        
        return output, None

    def init_weights(self,module):
        for name, param in module.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)





class LSTMSkillPreferencePredictor(torch.nn.Module):
    def __init__(self,offer_encoder,mind_dim,payment_emb_dim,output_dim,skill_softmax=False):
        super(LSTMSkillPreferencePredictor,self).__init__()
        self.mind_dim = mind_dim
        self.payment_emb_dim = payment_emb_dim
        # self.num_payments = f
        self.output_dim = output_dim
        self.payment_emb = offer_encoder
        self.lstm = nn.LSTMCell(payment_emb_dim+mind_dim,mind_dim)
        self.preference_pred = nn.Linear(mind_dim,output_dim)
        self.skill_pred = nn.Linear(mind_dim,output_dim)
        self.skill_softmax = skill_softmax
        
    def forward(self,mind,payment,hidden):
        pmt_emb = self.payment_emb(payment)
        inputs = torch.cat([mind,pmt_emb],dim=-1)
        (hx,cx) = self.lstm(inputs,hidden)
        pref_pred = F.log_softmax(self.preference_pred(hx))
        if self.skill_softmax:
            skill_pred = F.log_softmax(self.skill_pred(hx))
        else:
            skill_pred = F.sigmoid(self.skill_pred(hx))
        return pref_pred,skill_pred,(hx,cx)
    def init_weights(self,module):
        for name, param in module.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)



class SkillPreferencePredictor(torch.nn.Module):
    def __init__(self,mind_dim,output_dim,skill_softmax=False):
        super(SkillPreferencePredictor,self).__init__()
        self.mind_dim = mind_dim
        self.output_dim = output_dim
        self.transform = nn.Linear(mind_dim,mind_dim*2)
        self.preference_pred = nn.Linear(mind_dim*2,output_dim)
        self.skill_pred = nn.Linear(mind_dim*2,output_dim)
        self.skill_softmax = skill_softmax
    def forward(self,mind):
        hidden = F.relu(self.transform(mind))
        pref_pred = F.log_softmax(self.preference_pred(hidden))
        if self.skill_softmax:
            skill_pred = F.log_softmax(self.skill_pred(hidden))
        else:
            skill_pred = F.sigmoid(self.skill_pred(hidden))
        return pref_pred,skill_pred


class ReverseModel(torch.nn.Module):
    def __init__(self,mind_dim,output_dim):
        print(output_dim)
        super(ReverseModel,self).__init__()
        self.layer1 = nn.Linear(mind_dim*2,mind_dim*4)
        self.layer2 = nn.Linear(mind_dim*4,output_dim)
    def forward(self,minds_0,minds_1):
        minds_cat = torch.cat([minds_0,minds_1],dim=-1)
        # print(minds_cat.size())
        x = F.relu(self.layer1(minds_cat))
        predicted_action = F.log_softmax(self.layer2(x))
        return predicted_action


# class Decoder(torch.nn.Module):
#     def __init__(self,output_dim,input_dim):
#         super().__init__()
#         self.input_dim = input_dim
#         self.output_dim = output_dim
#         self.hid_dim = hid_dim
#         self.n_layers = n_layers
        
#         # self.embedding = nn.Embedding(input_dim, emb_dim)
        
#         # self.rnn = nn.LSTM(input_dim, hid_dim, n_layers, dropout = dropout)
#         self.fc_in = nn.Linear(input_dim,emb_dim)
#         self.rnn = nn.LSTMCell(input_dim,output_dim)
        
#         # self.action_out = nn.Linear(hid_dim, output_dim)
        
#         self.dropout = nn.Dropout(dropout)
        
#     def forward(self, input, hidden, cell):
        
#         #input = [batch size]
#         #hidden = [n layers * n directions, batch size, hid dim]
#         #cell = [n layers * n directions, batch size, hid dim]
        
#         #n directions in the decoder will both always be 1, therefore:
#         #hidden = [n layers, batch size, hid dim]
#         #context = [n layers, batch size, hid dim]
        
#         # input = input.unsqueeze(0)

#         #input = [1, batch size]
        
#         # embedded = self.dropout(self.embedding(input))
#         # print(embedded.size())
        
        
#         #embedded = [1, batch size, emb dim]
                
#         # output, (hidden, cell) = self.rnn(input, (hidden, cell))
#         rnn_input = self.fc_in(input)
#         (hidden,cell) = self.rnn(rnn_input,(hidden,cell))
#         output = hidden
#         #output = [seq len, batch size, hid dim * n directions]
#         #hidden = [n layers * n directions, batch size, hid dim]
#         #cell = [n layers * n directions, batch size, hid dim]
        
#         #seq len and n directions will always be 1 in the decoder, therefore:
#         #output = [1, batch size, hid dim]
#         #hidden = [n layers, batch size, hid dim]
#         #cell = [n layers, batch size, hid dim]
#         # prediction = F.log_softmax(self.fc_out(output))
        

#         #prediction = [batch size, output dim]
        
#         return output,hidden, cell


# class DecisionDecoder(torch.nn.Module):
#     def __init__(self,output_dim,input_dim):
#         super().__init__()
#         self.input_dim = input_dim
#         self.output_dim = output_dim

#         # self.embedding = nn.Embedding(input_dim, emb_dim)
        
#         # self.rnn = nn.LSTM(input_dim, hid_dim, n_layers, dropout = dropout)
#         # self.fc_in = nn.Linear(input_dim,emb_dim)
#         self.rnn = nn.LSTM(input_dim,output_dim,2)
#         self.fc_out = nn.Linear(output_dim,output_dim)
#         self.init_weights(self.rnn)
#         self.init_weights(self.fc_out)
#         # self.action_out = nn.Linear(hid_dim, output_dim)

#     def forward(self, inputs):
#         print(inputs.size())
#         x,(hidden,cell) = self.rnn(inputs)
#         print(x)
#         x = F.relu(self.fc_out(x))
#         print(x.size())
#         return x

#     def init_weights(self,module):
#         for name, param in module.named_parameters():
#             nn.init.uniform_(param.data, -0.08, 0.08)

class DecisionDecoder(torch.nn.Module):
    def __init__(self,output_dim,input_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # self.embedding = nn.Embedding(input_dim, emb_dim)
        
        # self.rnn = nn.LSTM(input_dim, hid_dim, n_layers, dropout = dropout)
        # self.fc_in = nn.Linear(input_dim,emb_dim)
        self.rnn = nn.LSTM(input_dim,output_dim,2)
        self.fc_out = nn.Linear(input_dim,output_dim)
        self.init_weights(self.rnn)
        self.init_weights(self.fc_out)
        # self.action_out = nn.Linear(hid_dim, output_dim)

    def forward(self, inputs):
        # print(inputs.size())
        # x,(hidden,cell) = self.rnn(inputs)
        # print(x)
        x = F.relu(self.fc_out(inputs))
        print(x.size())
        return x

    def init_weights(self,module):
        for name, param in module.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)



# class DecisionDecoder(torch.nn.Module):
#     def __init__(self, input_dim,output_dim, emb_dim, hid_dim, n_layers, dropout):
#         super().__init__()
#         self.decoder = Decoder(input_dim,output_dim, emb_dim, hid_dim, n_layers, dropout)
#         self.fc_out = nn.Linear(hid_dim, output_dim)
        
#     def forward(self, hidden,cell,contracts,state_embeddings):
#         #src = [src len, batch size]
#         #trg = [trg len, batch size]
#         #teacher_forcing_ratio is probability to use teacher forcing
#         #e.g. if teacher_forcing_ratio is 0.75 we use ground-truth inputs 75% of the time
#         batch_size = contracts.shape[1]
#         trg_len = contracts.shape[0]
#         trg_vocab_size = self.decoder.output_dim
        
#         #tensor to store decoder outputs
#         # outputs = torch.zeros(trg_len, batch_size, trg_vocab_size).to(hidden.device)
#         #last hidden state of the encoder is used as the initial hidden state of the decoder
#         outputs = []
#         #first input to the decoder is the <sos> tokens
#         for t in range(trg_len):
#             print(contracts[t])
#             input = torch.cat([contracts[t],state_embeddings[t]],dim=-1)
#             print(input)
#             #insert input token embedding, previous hidden and previous cell states
#             #receive output tensor (predictions) and new hidden and cell states
#             output,hidden, cell = self.decoder(input,hidden,cell)
#             logits = self.fc_out(output.squeeze(0))
#             outputs.append(logits)
#         print(outputs)
#         return outputs



# class DecisionPredictor(torch.nn.Module):
#     def __init__(self,input_dim,pmt_emb_dim,goal_emb_dim,nb_goal_types,nb_pay_types):
#         super(DecisionPredictor, self).__init__()
#         self.input_dim = input_dim
#         # self.hidden_dim = hidden_dim
#         self.pmt_emb_dim = pmt_emb_dim
#         self.goal_emb_dim = goal_emb_dim
#         self.nb_goal_types = nb_goal_types
#         self.nb_pay_types = nb_pay_types
#         self.goal_embedding = torch.nn.Embedding(nb_goal_types,goal_emb_dim)
#         self.pmt_embedding = torch.nn.Embedding(nb_pay_types,pmt_emb_dim)
#         # print(self.pmt_embedding)
#         self.l1 = nn.Linear(input_dim,input_dim*2)
#         self.l2 = nn.Linear(input_dim*2,input_dim)
#         self.out = nn.Linear(input_dim,2)
    

#     def forward(self,mind,pmt,goal):
#         # print(self.pmt_embedding(torch.tensor([0])))
#         # print(pmt)
#         pmt_emb = self.pmt_embedding(pmt).squeeze(1).contiguous()
#         # print(pmt_emb.size())
#         goal_emb = self.goal_embedding(goal).squeeze(1).contiguous()
#         # print(goal_emb.size())
#         # print(mind.size())
#         inputs = torch.cat([mind,pmt_emb,goal_emb],dim=-1)
#         # print(inputs)
#         x = F.relu(self.l1(inputs))
#         x = F.relu(self.l2(x))
#         # print(x.size())
#         x = F.log_softmax(self.out(x),dim=-1)
#         return x




        # self.decision_predictor = DecisionPredictor(
        #     input_dim = self.mind_dim+args.pmt_emb_dim+args.goal_emb_dim,
        #     hidden_dim = args.hidden_dim,
        #     pmt_emb_dim=args.pmt_emb_dim,
        #     goal_emb_dim=args.goal_emb_dim,
        #     nb_goal_types = self.env.nb_goal_types,
        #     nb_pay_types = self.env.nb_pay_types


        # )