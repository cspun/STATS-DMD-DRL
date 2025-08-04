# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import print_function
from __future__ import absolute_import
from __future__ import division
import numpy as np
from pathlib import Path
import sys
import random
import time
import math
import pickle

import torch
from torch import nn
from torch.autograd import Variable
import torch.optim as optim
import os
from models.policy_value_modules import WorkerStatsEncoder, MindPolicyPredHist, ActorCriticFusionVGVCHist,DecisionPredictor,SkillPreferencePredictor,DecisionDecoder,\
    LSTMDecisionPredictor,LSTMTypePredictor,MLPTypePredictor,ReverseModel,LSTMSkillPreferencePredictor
from models.state_modules import OfferEncoder,OfferComparisionEncoder
from sampler import EGreedy, ArgMax
from utils.utils import *
from utils.game_statistics import *
from envs.resource_collection import *
from envs.crafting import *
from .worker_agents import *
import time
import torch.nn.functional as F
np.set_printoptions(precision=2, suppress=True)


def _str2class(str):
    """call a class using a string"""
    return getattr(sys.modules[__name__], str)


class M3RL:
    """
    M^3RL: Mind-aware Mulit-agent Management Reinforcement Learning 
    """
    def __init__(self, args):
        self.args = args
        # random seed
        random.seed(args.seed)
        # specify environment
        self.allow_history = args.allow_history
        self.decision_in_state = args.decision_in_state
        self.env = _str2class(args.exp_name)(nb_agent_types=args.nb_agent_types,
                                             nb_resource_types=args.nb_resource_types,
                                             nb_pay_types=args.nb_pay_types,
                                             include_type=False,
                                             obstacle=args.obstacle)
        # print(self.env)
        # build model
        self.hist_module = WorkerStatsEncoder(
                                        stats_dim=args.nb_resource_types * \
                                            (args.nb_pay_types + \
                                             args.max_episode_length // args.window_size), 
                                        hist_dim=args.hist_dim)
        # self.decision_predictor = DecisionPredictor(
        #     input_dim = args.mind_dim+args.pmt_emb_dim+args.goal_emb_dim,
        #     pmt_emb_dim=args.pmt_emb_dim,
        #     goal_emb_dim=args.goal_emb_dim,
        #     nb_goal_types = self.env.nb_goal_types,
        #     nb_pay_types = self.env.nb_pay_types + 1


        # )
        # self.mind_tracker = MindPolicyPredHist(
        #                                 state_dim=self.env.obs_dim, 
        #                                 reward_dim=self.env.nb_goal_types * self.env.nb_pay_types,
        #                                 action_size=self.env.action_size,
        #                                 goal_dim=self.env.nb_goal_types,
        #                                 nb_channels=args.nb_channels,
        #                                 latent_dim=args.latent_dim,
        #                                 mind_dim=args.mind_dim,
        #                                 hist_dim=args.hist_dim,
        #                                 lstm=args.lstm_mind,
        #                                 fusion=args.fusion,
        #                                 att_norm=args.att_norm,
        #                                 pooling=args.pooling,
        #                                 activation='linear',
        #                                 allow_history=self.allow_history,
        #                                 decision_in_state = self.decision_in_state,
        #                                 commit_dim = self.env.nb_goal_types + 1,
        #                                 skill_pref_in_state = (self.args.preference_pred and self.args.skill_pref_in_state)
        #                                 )
        if args.offer_comparison_encoding:
            self.offer_comparison_encoder = OfferComparisionEncoder(input_dim=args.pmt_emb_dim*2+1,output_dim=args.latent_dim)
        self.mind_tracker = MindPolicyPredHist(
                                        state_dim=self.env.obs_dim, 
                                        reward_dim=self.env.nb_goal_types * self.env.nb_pay_types,
                                        action_size=self.env.action_size,
                                        goal_dim=self.env.nb_goal_types,
                                        nb_channels=args.nb_channels,
                                        latent_dim=args.latent_dim,
                                        mind_dim=args.mind_dim,
                                        hist_dim=args.hist_dim,
                                        lstm=args.lstm_mind,
                                        fusion=args.fusion,
                                        att_norm=args.att_norm,
                                        pooling=args.pooling,
                                        activation='linear',
                                        allow_history=self.allow_history,
                                        decision_in_state = self.decision_in_state,
                                        commit_dim = self.env.nb_goal_types + 1,
                                        skill_pref_in_state = (self.args.preference_pred and self.args.skill_pref_in_state),
                                        in_episode_success_history = self.args.in_episode_success_history,
                                        decision_encoder = self.offer_comparison_encoder if args.offer_comparison_encoding else None)
        self.state_size = self.mind_tracker.mind_tracker_dim
        self.offer_encoder = OfferEncoder(self.env.nb_goal_types * self.env.nb_pay_types,args.pmt_emb_dim*2,args.pmt_emb_dim)
        if args.state_prediction:
            if args.state_predictor_lstm:
                self.state_predictor = LSTMTypePredictor(self.offer_encoder,\
                                    args.mind_dim,args.pmt_emb_dim,args.mind_dim)
            else:
                self.state_predictor = MLPTypePredictor(self.offer_encoder,\
                                    args.mind_dim,args.pmt_emb_dim,args.mind_dim)
        if args.decision_predictor_lstm:
            self.decision_predictor = LSTMDecisionPredictor(self.offer_encoder,\
                                    args.mind_dim,args.pmt_emb_dim,args.mind_dim)
        else:
            # input_dim,output_dim, emb_dim, hid_dim, n_layers, dropout
            self.decision_predictor = DecisionPredictor(self.offer_encoder,\
                                    args.mind_dim,args.pmt_emb_dim,args.mind_dim) #def __init__(self,num_payments,mind_dim,payment_emb_dim,hidden_dim)
        # print(self.env.nb_pay_types)
        if args.reverse:
            self.reverse_model = ReverseModel(args.mind_dim,self.env.nb_goal_types * self.env.nb_pay_types)
        self.manager_module = ActorCriticFusionVGVCHist(
                                        state_dim=self.env.obs_dim,
                                        goal_dim=self.env.nb_goal_types,
                                        resource_dim=self.env.nb_pay_types,
                                        latent_dim=args.latent_dim,
                                        mind_dim=args.mind_dim,
                                        hist_dim=args.hist_dim,
                                        fusion=args.fusion,
                                        att_norm=args.att_norm,
                                        pooling=args.pooling,
                                        policy_activation=args.policy_activation,
                                        allow_history=self.allow_history,
                                        offer_comparison = args.offer_comparison_encoding
                                        )
        if args.lstm_skill_pref:
            #    def __init__(self,num_payments,mind_dim,payment_emb_dim,output_dim,skill_softmax=False):

            # from models.policy_value_modules import LSTMSkillPreferencePredictor as SkillPreferencePredictor
            if 'Collection' in self.args.exp_name:
                self.skill_pref_predictor = LSTMSkillPreferencePredictor(self.offer_comparison_encoder,\
                mind_dim=args.mind_dim,payment_emb_dim=args.pmt_emb_dim,output_dim=self.env.nb_goal_types,skill_softmax = args.skill_softmax)
            if 'Crafting_v1' in self.args.exp_name or 'Crafting_v2' in self.args.exp_name or 'Crafting_v5' in self.args.exp_name or "Crafting_v6" in self.args.exp_name or  "Crafting_v8" in self.args.exp_name or "Crafting_v9" in self.args.exp_name: 
                                self.skill_pref_predictor = LSTMSkillPreferencePredictor(self.offer_comparison_encoder,\
                mind_dim=args.mind_dim,payment_emb_dim=args.pmt_emb_dim,output_dim=4,skill_softmax = args.skill_softmax)
            elif 'Crafting' in self.args.exp_name:
                self.skill_pref_predictor = LSTMSkillPreferencePredictor(self.offer_comparison_encoder,\
                mind_dim=args.mind_dim,payment_emb_dim=args.pmt_emb_dim,output_dim=self.env.nb_goal_types,skill_softmax = args.skill_softmax)
        else:
            if 'Collection' in self.args.exp_name:
                self.skill_pref_predictor = SkillPreferencePredictor(mind_dim=args.mind_dim,output_dim=self.env.nb_goal_types,skill_softmax = args.skill_softmax)
            if 'Crafting_v1' in self.args.exp_name or 'Crafting_v2' in self.args.exp_name or 'Crafting_v5' in self.args.exp_name or "Crafting_v6" in self.args.exp_name or  "Crafting_v8" in self.args.exp_name or "Crafting_v9" in self.args.exp_name: 
                self.skill_pref_predictor = SkillPreferencePredictor(mind_dim=args.mind_dim,output_dim=4,skill_softmax = args.skill_softmax)
            elif 'Crafting' in self.args.exp_name:
                self.skill_pref_predictor = SkillPreferencePredictor(mind_dim=args.mind_dim,output_dim=self.env.nb_goal_types,skill_softmax = args.skill_softmax)

        if self.args.cuda:
            self.hist_module.cuda()
            self.mind_tracker.cuda()
            self.manager_module.cuda()
            self.decision_predictor.cuda()
            if self.args.state_prediction:
                self.state_predictor.cuda()
            self.skill_pref_predictor.cuda()
            if self.args.reverse:
                self.reverse_model.cuda()
        self.run_name = "seed{}_nbagents{}_nbres{}_nbpay{}_intvl{}_noise{}_il{}_decision{}_declstm{}_history{}_decision_in_state{}_skill_{}softmax{}_pref_{}_sp_in_state{}_grad_{}_run{}" \
                        .format(args.seed,
                                args.max_nb_agents,
                                args.max_nb_resources,
                                args.nb_pay_types,
                                args.interval,
                                args.noise,
                                int(args.IL),
                                int(args.decision_pred),
                                args.decision_predictor_lstm,
                                args.allow_history,
                                args.decision_in_state,
                                args.skill_pred,
                                args.skill_softmax,
                                args.preference_pred,
                                args.skill_pref_in_state,
                                args.gradient_accumulate,
                                args.suffix)

        self.checkpoint_dir = "".join([args.checkpoint_dir, '/', args.exp_name, '/', self.run_name])
        p = Path(self.checkpoint_dir)
        if not p.is_dir():
            p.mkdir(parents = True)
        self.record_dir = "".join([args.record_dir, "/", args.exp_name, '/', self.run_name])
        p = Path(self.record_dir)
        if not p.is_dir():
            p.mkdir(parents = True)

        # for sampling bonus
        self.sampler_egreedy = EGreedy(self.env.nb_pay_types, 
                                       args.init_epsilon, 
                                       args.final_epsilon, 
                                       args.max_exp_steps)
        # for sampling goal
        self.sampler_egreedy0 = EGreedy(self.env.nb_resource_types, 
                                       0, 
                                       0, 
                                       args.max_exp_steps)
        # for sampling goal during agent-wise exploration (uniform samples)
        self.sampler_exp = EGreedy(self.env.nb_resource_types, 0, 0, args.max_exp_steps)
        # for predicting action
        self.sampler_argmax = ArgMax(self.env.action_size)
        self.worker_agents = [] # worker agents
        self.worker_stats = dict() # work agents' UCB style stats

    def encode_history_workers(self): #TODO:disable history encoders
        """encode the recent history of all present agents in the game"""
        hist_mind_list = []
        for agent in self.env.agents:
            agent_identity = agent['identity']
            hist_mind = self.hist_module(self.worker_stats[agent_identity].get_stats_var(self.args.cuda))
            hist_mind_list.append(hist_mind)
        self.hist_minds = torch.cat(hist_mind_list)

    def select_actions_workers(self, goal_list, payment_list,received_rewards):
        """get ground-truth action based on ground-truth policy"""
        return [worker_agent.select_action(self.env, goal, payment,received_reward)[0] 
                    for worker_agent, goal, payment,received_reward in zip(self.worker_agents, goal_list, payment_list,received_rewards)]
    def select_decisions_workers(self, goal_list, payment_list,received_rewards):
        # print(received_rewards)
        """get ground-truth action based on ground-truth policy"""
        return [worker_agent.make_decision(self.env, goal, payment,received_reward)
                    for worker_agent, goal, payment,received_reward in zip(self.worker_agents, goal_list, payment_list,received_rewards)]

    def pred_acceptance_workers(self,model,minds,rewards,hidden):
        '''
        input: mind,goal,payment

        output: probability of accepting the new goal
        '''

        cuda = self.args.cuda
        # print(payments)
        # assigned_goals_var = to_Variable(torch.from_numpy(np.array(assigned_goals)).view(-1,1),cuda).to(torch.long)
        # payments_var = to_Variable(torch.from_numpy(np.array(payments)).view(-1,1),cuda).to(torch.long)
        reward_var = to_Variable(torch.FloatTensor(rewards),cuda)
        # print(payments)
        pred_decisions,hidden = model(minds,reward_var,hidden)
        # print(pred_decisions)
        # pred_decisions = list(np.argmax(pred_decisions.cpu().data.numpy()))
        return pred_decisions,hidden

    def pred_actions_workers(self, model,prev_actions,prev_rewards,prev_signed_contracts,prev_acceptance,cur_states, received_rewards, completion,
                                hidden_mind,prev_preferences=None,prev_skills=None): #model is mind_tracker
        
        """predicting actions"""
        cuda = self.args.cuda
        cur_states_var  = torch.cat([to_Variable(torch.from_numpy(state).float().unsqueeze(0), cuda) 
                                    for state in cur_states])
        prev_actions_var = torch.cat([to_Variable(expand(one_hot(prev_action, self.env.action_size), 
                                    (self.env.action_size, 
                                     self.env.map_dim[0], self.env.map_dim[1])), cuda)
                                    for prev_action in prev_actions])
        # prev_commits_var = torch.cat([to_Variable(one_hot(prev_commit,self.env.nb_goal_types+1),cuda) for prev_commit in prev_commits])
        
        rewards_var = torch.cat([to_Variable(expand(torch.FloatTensor(reward).unsqueeze(0), 
                                    (self.env.nb_goal_types * self.env.nb_pay_types, 
                                     self.env.map_dim[0], self.env.map_dim[1])), cuda)
                                    for reward in received_rewards])
        prev_r_var = to_Variable(torch.FloatTensor(prev_rewards),cuda)
        prev_signed_var = to_Variable(torch.FloatTensor(prev_signed_contracts),cuda)
        prev_accept_var = to_Variable(torch.FloatTensor(prev_acceptance).reshape(-1,1),cuda)
        # print(completion)
        completion_var = to_Variable(torch.FloatTensor(completion),cuda)
        if self.args.offer_comparison_encoding:
            encoded_prev_r = self.offer_encoder(prev_r_var)
            encoded_prev_signed = self.offer_encoder(prev_signed_var)
            prev_compare = torch.cat([encoded_prev_r,encoded_prev_signed],dim=-1)
            # print(prev_compare.size())
            minds, pred_policies, hidden_mind,state_features\
            = model(prev_actions_var,prev_compare,prev_accept_var,rewards_var, cur_states_var, self.hist_minds, hidden_mind,completion_var,prev_preferences,prev_skills)

        # print(prev_r_var)
        # print(prev_accept_var)
        else:
            minds, pred_policies, hidden_mind,state_features\
                = model(prev_actions_var,prev_r_var,prev_accept_var,rewards_var, cur_states_var, self.hist_minds, hidden_mind,completion_var,prev_preferences,prev_skills)
        if (self.env.steps + 1) % self.args.t_max == 0: # maximum bptt length
            hidden_mind = self._break_chain(hidden_mind)
        pred_actions = list(self.sampler_argmax.sample(np.exp(pred_policies.cpu().data.numpy())))

        return minds, pred_policies, pred_actions, hidden_mind,state_features
    
    # def pred_acceptance_workers
    def act_workers(self, prev_actions, prev_rewards,prev_acceptance,cur_states,prev_signed_contracts,received_rewards, 
                       goal_list, payment_list, hidden_mind,prev_preferences,prev_skills,completion,decision_hidden=None,skill_hidden=None,verbose=0):
        # print(completion)
        cuda = self.args.cuda
        """act one step in the env"""
        
        currently_signed_goals = prev_signed_contracts
        # print("abcde",currently_signed_goals)
        _ = self.select_decisions_workers(goal_list, payment_list,received_rewards)
        commits = [agent.goal for agent in self.worker_agents]
        # print(commits)
        # if self.args.truthful_reporting:
        #     acceptance = [int((self.worker_agents[i].acceptance==1) and  \
        #         (self.env.agents[self.worker_agents[i].agent_id]['speed'][goal_list[i]]>0)) for i in range(len(goal_list))]
        #     # print(acceptance)
        # else:
        acceptance = [agent.acceptance for agent in self.worker_agents]
        if self.args.decision_pred:
            predicted_acceptance,decision_hidden = self.pred_acceptance_workers(self.decision_predictor,hidden_mind[0],received_rewards,None)
        else:
            decision_hidden = None
            predicted_acceptance = torch.FloatTensor([0.0]).cuda()
        minds, pred_policies, pred_actions, hidden_mind,state_features = \
            self.pred_actions_workers(self.mind_tracker,
                                         prev_actions,prev_rewards,currently_signed_goals,acceptance,
                                         cur_states, received_rewards, completion,hidden_mind,prev_preferences,prev_skills) #TODO: also need to predict acceptance
        gt_actions = self.select_actions_workers(goal_list, payment_list,received_rewards)

        # print(acceptance)
        if self.args.skill_pred or self.args.preference_pred:
            # print(minds)
            rewards_var = to_Variable(torch.FloatTensor(received_rewards),cuda)
            acceptance_var = to_Variable(torch.FloatTensor(acceptance).reshape(-1,1),cuda)
            inputs = torch.cat([rewards_var,acceptance_var],dim=1)
            # print(inputs.size())
            if self.args.detach_sp_predictor:
                minds_ = minds.detach()
            else:
                minds_ = minds
            if self.args.lstm_skill_pref:
                pred_preferences,pred_skills,skill_hidden = self.skill_pref_predictor(minds_,inputs,skill_hidden)
            else:
                skill_hidden = None
                pred_preferences,pred_skills = self.skill_pref_predictor(minds_)
        else: pred_preferences,pred_skills,skill_hiden = None, None, None
        
        # print('commits:', commits)
        # print('accept',acceptance)
        if verbose > 1:
            print('commits:', commits)
        gt_actions_names = [self.env.action_space[gt_action] for gt_action in gt_actions]
        # print("previous",prev_rewards)
        # print("current",received_rewards)
        # accepted_contract_temp = 
        self.env.send_action(list(range(self.env.nb_agents)), gt_actions_names)
        gt_rewards, gt_costs, agents_reached_goal, term = \
            self.env.step(commits=commits, payments=payment_list)    
        # when finished the task, the commitment no longer holds   
        
        
        for goal in range(self.env.nb_goal_types):
            for agent_id in agents_reached_goal[goal]:
                self.worker_agents[agent_id].goal = -1

        
        # print(goal_list)
        # print(minds)
        # predicted_acceptance = self.pred_acceptance_workers(self.decision_predictor,minds,goal_list,payment_list)
        if self.args.state_prediction:
            predicted_state,state_hidden = self.pred_acceptance_workers(self.state_predictor,minds,received_rewards,None)
        else:
            predicted_state = None
            state_hidden = None

        # elif self.args.decision_predictor_lstm:
        #     predicted_acceptance,decision_hidden = self.pred_acceptance_workers(self.decision_predictor,minds,received_rewards,decision_hidden)

        # print(predicted_acceptance)
        for agent_id, agent, goal, pay, commit in zip(range(self.env.nb_agents), self.env.agents, goal_list, payment_list, commits):
            self.worker_stats[agent['identity']].update_commit(goal, pay, int(commit == goal))
            if commit != goal: # worker did not sign the contract #TODO: return a flag
                if self.worker_agents[agent_id].last_goal != -1 and self.commit_steps[agent['identity']] > 0: # previous unsuccessful commitment
                    self.worker_stats[agent['identity']].update_success(self.worker_agents[agent_id].last_goal, self.commit_steps[agent['identity']], 0.0)
                self.commit_steps[agent['identity']] = 0
                # acceptance.append(0)
            else: # worker signed the contract # TODO:return a flag
                if goal == self.worker_agents[agent_id].last_goal: # same contract
                    self.commit_steps[agent['identity']] += 1
                else: # new contract #TODO: return a flag
                    self.commit_steps[agent['identity']] = 1
                if agent_id in agents_reached_goal[goal]:
                    self.worker_stats[agent['identity']].update_success(goal, self.commit_steps[agent['identity']], 1.0)
                    # print("accepted",self.worker_agents[agent_id].accepted_contract)
                    completion[agent_id][np.argmax(np.array(self.worker_agents[agent_id].accepted_contract))] += 1
                    self.worker_agents[agent_id].accepted_contract = [0 for i in range(self.env.nb_goal_types*self.env.nb_pay_types)]
                    currently_signed_goals[agent_id] = [0 for i in range(self.env.nb_goal_types*self.env.nb_pay_types)]

                elif self.env.steps == self.args.max_episode_length: # last time step
                    self.worker_stats[agent['identity']].update_success(goal, self.commit_steps[agent['identity']], 0.0)

                # acceptance.append(1)
                
        return minds, pred_policies, gt_actions, commits, hidden_mind, gt_rewards, gt_costs, term,acceptance,predicted_acceptance,pred_preferences,pred_skills,state_features,decision_hidden,predicted_state,state_hidden,skill_hidden,completion,currently_signed_goals

    def generate_reward(self, model, cur_states_var, minds,offer_comparison_encoder):
        """generate rewards based on manager policy"""
        hist_mind_list = list(self.hist_minds.split(1))
        policies_goal, policies_pay, value, value_pay = \
            model(cur_states_var, minds, hist_mind_list,offer_comparison_encoder)

        goals = self.sampler_egreedy0.sample(policies_goal.data.cpu().numpy(), self.args.cuda)
        payments = self.sampler_egreedy.sample(policies_pay.data.cpu().numpy(), self.args.cuda)
        goal_list = list(goals.data.cpu().numpy().reshape((-1,)))
        payment_list = list(payments.data.cpu().numpy().reshape((-1,)))
        received_rewards = rewards_from_goals_payments(goal_list,
                                                       payment_list,
                                                       self.env.nb_goal_types,
                                                       self.env.nb_pay_types)

        return policies_goal, policies_pay, Variable(goals.data), Variable(payments.data), goal_list, payment_list, \
               received_rewards, value, value_pay

    def act_manager(self, cur_states, minds,offer_emb=None):
        """act one step by the manager policy"""
        cur_states_var = [to_Variable(torch.from_numpy(state).float().unsqueeze(0), self.args.cuda) 
                                for state in cur_states]
        mind_list = list(minds.split(1))

        policies_goal, policies_pay, goals, payments, goal_list, payment_list, \
        received_rewards, value, value_pay = \
            self.generate_reward(self.manager_module, cur_states_var, mind_list,offer_emb)

        return policies_goal, policies_pay, goals, payments, goal_list, payment_list, \
               received_rewards, value, value_pay

    def rollout(self, nb_agents=2, nb_resources=2, 
                verbose=0,exploring=False,test=False):
        """rollout for an episode"""
        self.env.setup(nb_agents=nb_agents, nb_resources=nb_resources,
                       episode_id=self.episode_id if test else None)
        if self.args.exp_name.startswith('Collection'):
            self.worker_agents = [Collector(agent_id,self.args.truthful_reporting) for agent_id in range(nb_agents)]
        elif self.args.exp_name.startswith('Crafting'):
            self.worker_agents = [Crafter(agent_id,self.args.truthful_reporting) for agent_id in range(nb_agents)]
        else:
            raise ValueError('Invalid environment ({})!'.format(self.args.exp_name))
        if test:
            is_exploring = [False] * self.env.nb_agents
        elif exploring:
            is_exploring = [True]* self.env.nb_agents
        else:
            is_exploring = [True if random.random() < self.args.eps else False for _ in range(self.env.nb_agents)]
        for agent_id, agent in enumerate(self.env.agents):
            if agent['identity'] not in self.worker_stats:
                self.worker_stats[agent['identity']] = WorkerStats(self.env.nb_goal_types, self.env.nb_pay_types, self.args.window_size,
                                                              self.args.max_episode_length, self.args.lr_stats) 
            self.worker_stats[agent['identity']].add_episode()
            if self.worker_stats[agent['identity']].nb_episodes > self.args.eps_episodes:
                is_exploring[agent_id] = False

        self.commit_steps = {agent['identity']: 0 for agent in self.env.agents} # length of the current commitment of each agent
        # encoding recent history
        self.encode_history_workers()
        
        # rollout trajectory for the on-policy update
        on_policy = {'policies_goal':        [None] * self.args.max_episode_length,
                     'policies_pay':         [None] * self.args.max_episode_length,
                     'goals':                [None] * self.args.max_episode_length,
                     'payments':             [None] * self.args.max_episode_length,
                     'commits':              [None] * self.args.max_episode_length,
                     'value':                [None] * self.args.max_episode_length,
                     'value_pay':            [None] * self.args.max_episode_length,  
                     'pred_policies':        [None] * self.args.max_episode_length,
                     'gt_rewards':           [None] * self.args.max_episode_length,
                     'gt_costs':             [None] * self.args.max_episode_length,
                     'cur_states':           [None] * self.args.max_episode_length, 
                     'gt_actions':           [None] * self.args.max_episode_length, 
                     'received_rewards':     [None] * self.args.max_episode_length, 
                     'done':                 [None] * self.args.max_episode_length,
                     'manager_takes_action': [False] * self.args.max_episode_length,
                     'acceptance':           [None] * self.args.max_episode_length,
                     'predicted_acceptance': [None] * self.args.max_episode_length,
                     'mask':                 [None] * self.args.max_episode_length,
                     'minds':                [None] * self.args.max_episode_length,
                     'pred_skills':          [None] * self.args.max_episode_length,
                     'pred_preferences':     [None] * self.args.max_episode_length,
                     'predicted_state':      [None]*self.args.max_episode_length}
                    #  'state_features':       [None] * self.args.max_episode_length} 

        c_r_all = {goal: 0 for goal in range(self.env.nb_goal_types)} # initial cummulatitve rewards of all goals
        c_c_all = {pay: 0 for pay in range(self.env.nb_pay_types)} # initial commulative costs of levels of payments 

        hidden_mind, hidden_hist,decision_hidden,state_hidden,skill_hidden = self._create_hidden_states(self.env.nb_agents)

        commits = [-1] * self.env.nb_agents
        cur_states = self.env.get_world_agent_state_all() # initial state
        prev_actions = [self.env.action_size - 1 for _ in range(self.env.nb_agents)]
        prev_signed_contracts = [[0] * self.env.nb_goal_types * self.env.nb_pay_types for _ in range(self.env.nb_agents)]
        received_rewards_zero = [[0] * self.env.nb_goal_types * self.env.nb_pay_types for _ in range(self.env.nb_agents)]
        prev_rewards = [[0] * self.env.nb_goal_types * self.env.nb_pay_types for _ in range(self.env.nb_agents)]
        # print(prev_rewards)
        prev_acceptance = [0 for _ in range(self.env.nb_agents)]
        prev_preferences = to_Variable(torch.zeros(self.env.nb_agents,self.env.nb_goal_types),self.args.cuda)
        prev_skills = to_Variable(torch.zeros(self.env.nb_agents,self.env.nb_goal_types),self.args.cuda)
        
        # print(prev_acceptance)

        goals = torch.cat([self.sampler_exp.sample(self.worker_stats[agent['identity']].get_prob_commits(), self.args.cuda) 
                                for agent in self.env.agents]) 
        goal_list = list(goals.data.cpu().numpy().reshape((-1,)))
        goal_list = [int(g) for g in goal_list]
        payment_list = [0] * self.env.nb_agents
        completion = [[0 for i in range(self.env.nb_goal_types*self.env.nb_pay_types)] for j in range(self.env.nb_agents)]
        
        received_rewards = rewards_from_goals_payments(goal_list,
                                                       payment_list,
                                                       self.env.nb_goal_types,
                                                       self.env.nb_pay_types)
        
        minds, pred_policies, gt_actions, commits, hidden_mind, gt_rewards, gt_costs, term, \
        acceptance,predicted_acceptance,pred_preferences,pred_skills,\
        state_features,decision_hidden,predicted_state,state_hidden,skill_hidden,completion,prev_signed_contracts = \
                self.act_workers(prev_actions,prev_rewards,prev_acceptance,
                                    cur_states, prev_signed_contracts,received_rewards, goal_list, payment_list, \
                                    hidden_mind, prev_preferences,prev_skills,completion,decision_hidden,
                                    skill_hidden,verbose=verbose)
    
        t = 0
        done = term
        on_policy['policies_goal'][t] = None
        on_policy['policies_pay'][t] = None
        on_policy['goals'][t] = None
        on_policy['payments'][t] = None
        on_policy['commits'][t] = commits
        on_policy['value'][t] = None
        on_policy['value_pay'][t] = None
        on_policy['pred_policies'][t] = pred_policies
        on_policy['gt_rewards'][t] = [gt_rewards[goal] for goal in range(self.env.nb_goal_types)]
        on_policy['gt_costs'][t] = [gt_costs[pay] for pay in range(self.env.nb_pay_types)]
        on_policy['cur_states'][t] = cur_states
        on_policy['gt_actions'][t] = gt_actions
        on_policy['received_rewards'][t] = received_rewards
        on_policy['done'][t] = [done] * self.env.nb_agents
        on_policy['mask'][t] = [1] * self.env.nb_agents
        on_policy['predicted_acceptance'][t] = predicted_acceptance
        on_policy['acceptance'][t] = acceptance
        on_policy['minds'][t] = minds
        on_policy['pred_skills'][t] = prev_skills
        on_policy['pred_preferences'][t] = prev_preferences
        on_policy['manager_takes_action'][t] = True
        on_policy['predicted_state'][t] = predicted_state
        # on_policy['state_features'][t] = state_features.detach()

        cur_states = self.env.get_world_agent_state_all()


        while self.env.running:
            if verbose: self.env.print_state()

            if verbose > 1:
                print('is_exploring:', is_exploring)
            if self.args.offer_comparison_encoding:
                prev_r_var = to_Variable(torch.FloatTensor(prev_rewards),self.args.cuda)
                prev_signed_var = to_Variable(torch.FloatTensor(prev_signed_contracts),self.args.cuda)
                prev_accept_var = to_Variable(torch.FloatTensor(prev_acceptance).reshape(-1,1),self.args.cuda)
    # print(completion)
                completion_var = to_Variable(torch.FloatTensor(completion),self.args.cuda)
                encoded_prev_r = self.offer_encoder(prev_r_var)
                encoded_prev_signed = self.offer_encoder(prev_signed_var)
                prev_compare = torch.cat([encoded_prev_r,encoded_prev_signed],dim=-1)
                
                comparison_res = self.offer_comparison_encoder(torch.cat([prev_compare,prev_accept_var],dim=-1))
            else:
                comparison_res = None
            policies_goal, policies_pay, new_goals, new_payments, new_goal_list, new_payment_list, \
            new_received_rewards, value, value_pay = \
                self.act_manager(cur_states, minds,comparison_res)
            if t % self.args.interval == 0:
                on_policy['manager_takes_action'][t] = True
                payments = new_payments
                payment_list = copy.deepcopy(new_payment_list)
                # only update goals when not exploring
                for agent_id in range(self.env.nb_agents):
                    if not is_exploring[agent_id]:
                        goal_list[agent_id] = int(new_goal_list[agent_id])
                        # payment_list[agent_id] = int(new_payment_list[agent_id])
                goals = torch.LongTensor(goal_list).unsqueeze(-1)
                # goals = to_Variable(goals.cuda(), self.args.cuda)
                goals = to_Variable(goals, self.args.cuda)
                # payments = torch.LongTensor(payment_list).unsqueeze(-1)
                # payments = to_Variable(payments.cuda(), self.args.cuda)

                received_rewards = rewards_from_goals_payments(goal_list,
                                                               payment_list,
                                                               self.env.nb_goal_types,
                                                               self.env.nb_pay_types)
            else:
                on_policy['manager_takes_action'][t] = False
            if verbose > 1:
                print('policies_goal:\n', policies_goal.data.cpu().numpy())
                print('goals:\n', goal_list)
                print('policies_pay:\n', policies_pay.data.cpu().numpy())
                print('payments:\n', payment_list)
            minds, pred_policies, gt_actions, commits, hidden_mind, gt_rewards, gt_costs, term, acceptance,predicted_acceptance,\
            pred_preferences,pred_skills,state_features,decision_hidden,predicted_state,state_hidden,skill_hidden,completion,prev_signed_contracts = \
                self.act_workers(prev_actions, prev_rewards,prev_acceptance,cur_states, prev_signed_contracts,received_rewards,
                                    goal_list, payment_list, hidden_mind, prev_preferences,prev_skills,completion,decision_hidden,
                                    skill_hidden,verbose=verbose)

            done = 1 if term or self.env.steps >= self.args.max_episode_length else 0
            
            t = self.env.steps - 1
            on_policy['policies_goal'][t] = policies_goal
            on_policy['policies_pay'][t] = policies_pay
            on_policy['goals'][t] = goals
            on_policy['payments'][t] = payments
            on_policy['commits'][t] = commits
            on_policy['value'][t] = value
            on_policy['value_pay'][t] = value_pay
            on_policy['pred_policies'][t] = pred_policies
            on_policy['gt_rewards'][t] = [gt_rewards[goal] for goal in range(self.env.nb_goal_types)]
            on_policy['gt_costs'][t] = [gt_costs[pay] for pay in range(self.env.nb_pay_types)]
            on_policy['cur_states'][t] = cur_states
            on_policy['gt_actions'][t] = gt_actions
            on_policy['received_rewards'][t] = received_rewards
            on_policy['done'][t] = [done] * self.env.nb_agents
            on_policy['mask'][t] = [1] * self.env.nb_agents
            on_policy['acceptance'][t] = acceptance
            on_policy['predicted_acceptance'][t] = predicted_acceptance
            on_policy['minds'][t] = minds
            on_policy['pred_skills'][t] = pred_skills
            on_policy['pred_preferences'][t] = pred_preferences
            on_policy['predicted_state'][t] = predicted_state
            # on_policy['state_features'][t] = state_features.detach()

            for goal, reward in gt_rewards.items():
                c_r_all[goal] += reward
            for pay, cnt in gt_costs.items():
                c_c_all[pay] += cnt
            cur_states = self.env.get_world_agent_state_all() # next state
            prev_actions = copy.deepcopy(gt_actions)
            prev_rewards = copy.deepcopy(received_rewards)
            # prev_signed_contracts = copy.deepcopy(currently_signed_goals)
            prev_acceptance = copy.deepcopy(acceptance)
            if pred_skills is not None: prev_skills = pred_skills.detach().data.clone()
            if pred_preferences is not None: prev_preferences = pred_preferences.detach().data.clone()
            if done:
                break

        # padding
        while t < self.args.max_episode_length - 1:
            t += 1
            on_policy['policies_goal'][t] = policies_goal
            on_policy['policies_pay'][t] = policies_pay
            on_policy['goals'][t] = goals
            on_policy['payments'][t] = payments
            on_policy['commits'][t] = commits
            on_policy['value'][t] = value
            on_policy['value_pay'][t] = value_pay
            on_policy['pred_policies'][t] = pred_policies
            on_policy['gt_rewards'][t] = [gt_rewards[goal] for goal in range(self.env.nb_goal_types)]
            on_policy['gt_costs'][t] = [gt_costs[pay] for pay in range(self.env.nb_pay_types)]
            on_policy['cur_states'][t] = cur_states
            on_policy['gt_actions'][t] = [self.env.action_size - 1] * self.env.nb_agents
            on_policy['received_rewards'][t] = received_rewards_zero
            on_policy['done'][t] = [1] * self.env.nb_agents
            on_policy['mask'][t] = [0] * self.env.nb_agents
            on_policy['predicted_acceptance'][t] = 0
            on_policy['acceptance'][t] = [0]*self.env.nb_agents
            

        if verbose: self.env.print_state()
        
        return on_policy, c_r_all, c_c_all,minds,hidden_mind

    def train(self, init_checkpoint=0):
        """train the model"""
        args = self.args
        cuda = args.cuda
        nb_episodes = args.max_nb_episodes
        self.hist_module.train()
        self.mind_tracker.train()
        self.manager_module.train()
        self.optimizer_mind = optim.RMSprop(list(self.mind_tracker.parameters()) + \
                                              list(self.manager_module.parameters()) + list(self.decision_predictor.parameters())+list(self.skill_pref_predictor.parameters()), lr=args.lr_mind)
        # self.optimizer_manager = optim.RMSprop(list(self.hist_module.parameters()) + \
        #                                       list(self.mind_tracker.parameters()) + \
        #                                       list(self.manager_module.parameters())+list(self.skill_pref_predictor.parameters())+list(self.decision_predictor.parameters()), lr=args.lr_manager)
        if args.sp_sep_train:
            self.optimizer_sp = optim.RMSprop(list(self.skill_pref_predictor.parameters()), lr=args.lr_manager)
            self.optimizer_manager = optim.RMSprop(list(self.hist_module.parameters()) + \
                                              list(self.mind_tracker.parameters()) + \
                                              list(self.manager_module.parameters())+list(self.skill_pref_predictor.parameters())+list(self.decision_predictor.parameters()), lr=args.lr_manager)
        else:
            self.optimizer_manager = optim.RMSprop(list(self.hist_module.parameters()) + \
                                              list(self.mind_tracker.parameters()) + \
                                              list(self.manager_module.parameters())+list(self.skill_pref_predictor.parameters())+list(self.decision_predictor.parameters()), lr=args.lr_manager)
        # self.optimizer_decoder = optim.RMSprop(,lr=3e-6)
        cumulative_rewards = []
        cumulative_costs = []

        if init_checkpoint:
            # load model
            self.load_model(self.hist_module, self.checkpoint_dir + '/checkpoint_hist_' + str(init_checkpoint))
            self.load_model(self.mind_tracker, self.checkpoint_dir + '/checkpoint_mind_' + str(init_checkpoint))
            self.load_model(self.manager_module, self.checkpoint_dir + '/checkpoint_manager_' + str(init_checkpoint))

            # load rewards & costs
            data = pickle.load(open(self.record_dir + '/cumulative_rewards.pik', 'rb'))
            cumulative_rewards = data['cumulative_rewards'][:init_checkpoint]
            cumulative_costs = data['cumulative_costs'][:init_checkpoint]

            # load agent stats
            data = pickle.load(open(self.checkpoint_dir + '/worker_stats_{}.pik'.format(init_checkpoint), 'rb'))
            for identity, agent_stats in data.items():
                self.worker_stats[identity] = WorkerStats(self.env.nb_goal_types, self.env.nb_pay_types, self.args.window_size,
                                                     self.args.max_episode_length, self.args.lr_stats) 
                self.worker_stats[identity].set_stats(agent_stats['nb_commits'], agent_stats['ave_success'], 
                                                   agent_stats['nb_proposals'], agent_stats['ave_commit'], 
                                                   agent_stats['feat'], agent_stats['nb_episodes'])
            # load population
            self.env.load_population(self.checkpoint_dir + '/pop_{}.pik'.format(init_checkpoint))

            start_episode_id = init_checkpoint + 1
        else:
            self.env.generate_population(population_size=args.pop_size)
            start_episode_id = 1

        # update skills, given
        # a list of goals
        # the corresponding of #agents to be updated for each goal
        # and whether to increase or to decrease #agents that have the correspondign skills

        #TODO: disable population update
        if args.update_skill_pop != 0:
            self.env.update_population(nb_agents_list=args.update_skill_pop,
                                       goal_type_list=args.update_skill_goal,
                                       inc_list=args.update_skill_inc)

        self.sampler_egreedy.reset()

        if args.cuda:
            NLL_loss = nn.NLLLoss(reduce=False).cuda()
            MSE_loss = nn.MSELoss(reduce=False).cuda()
            BCE_loss = nn.BCELoss(reduce=False).cuda()
        else:
            NLL_loss = nn.NLLLoss(reduce=False)
            MSE_loss = nn.MSELoss(reduce=False)
            BCE_loss = nn.BCELoss(reduce=False)
        reward_weight_var = to_Variable(torch.FloatTensor(self.env.reward_weight).unsqueeze(0), cuda)
        cost_weight_var = to_Variable(torch.FloatTensor(self.env.cost_weight).unsqueeze(0), cuda)
        train_recs = []
        res = []
        il_res = []
        start_time = time.time()
        for episode_id in range(start_episode_id, nb_episodes):
            exploring = episode_id < self.args.encoder_only_episodes
            self.episode_id = episode_id
            on_policy, c_r_all, c_c_all,minds,hidden_mind = \
                self.rollout(nb_resources=args.max_nb_resources, 
                             nb_agents=args.max_nb_agents, verbose=args.verbose,exploring=exploring)
            cumulative_rewards.append(c_r_all)
            cumulative_costs.append(c_c_all)
            manager_reward = self.env.get_manager_reward(c_r_all)
            manager_cost = self.env.get_manager_cost(c_c_all)
            manager_gain = manager_reward - manager_cost
            train_recs.append(manager_gain)
            print("episode: #{} steps: {} reward: {} manager_gain: {} manager_reward: {} manager_cost: {}".format(episode_id, self.env.steps, c_r_all, manager_gain, manager_reward, manager_cost))
            

            
            # ===================== on-policy training =====================
            policy_goal_loss, policy_pay_loss = 0, 0
            value_loss = 0
            value_pay_loss = 0
            entropy_goal_loss, entropy_pay_loss = 0, 0
            action_pred_loss = 0
            decision_pred_loss = torch.FloatTensor([0.0]).to(minds.device)
            exploration_term = torch.FloatTensor([0.0]).to(minds.device)
            state_pred_loss = torch.FloatTensor([0.0]).to(minds.device)
            reverse_loss = torch.FloatTensor([0.0]).to(minds.device)
            action_pred_acc = 0
            decision_pred_acc = 0
            reverse_acc = 0
            T = 0
            T_action = 0
            T_decision = sum(on_policy['manager_takes_action'])
            warm_phase = episode_id - start_episode_id + 1 <= args.max_nb_episodes_warm
            
            for t in range(args.max_episode_length - 1, 0, -1):
                policies_goal = on_policy['policies_goal'][t]
                policies_pay  = on_policy['policies_pay'][t]
                goals     = on_policy['goals'][t]
                payments  = on_policy['payments'][t]
                value     = on_policy['value'][t]
                value_pay = on_policy['value_pay'][t]
                gt_reward = on_policy['gt_rewards'][t]
                gt_cost   = on_policy['gt_costs'][t]
                done      = on_policy['done'][t][0]
                mask      = on_policy['mask'][t][0]

                if mask == 0: continue

                gt_reward = torch.FloatTensor(gt_reward).unsqueeze(0)
                gt_cost = torch.FloatTensor(gt_cost).unsqueeze(0)
                gt_debt = torch.FloatTensor(gt_cost).unsqueeze(0) #for warm up training phase only
                
                if done: 
                    Vret = gt_reward
                    Vret_pay = gt_cost -(gt_debt if warm_phase else 0)
                else:
                    Vret = gt_reward + Vret * args.discount
                    Vret_pay = gt_cost - (gt_debt if warm_phase else 0) + Vret_pay * args.discount
                if (t - 1) % args.interval == 0:
                    exploration_v = torch.norm(value,p=1)
                    exploration_p = torch.norm(value_pay,p=1)
                    exploration_bonus = 1/(exploration_v+exploration_p)
                    
                    exploration_bonus *= (1-min(1,self.args.sr_decay*round((episode_id + 1)//30000)))*self.args.successor_explore*self.args.successor_loss_weight
                    exploration_term +=exploration_bonus
                    A = torch.matmul(to_Variable(Vret, cuda) - value, reward_weight_var.T) \
                            - torch.matmul(to_Variable(Vret_pay, cuda) - value_pay, cost_weight_var.T) + exploration_bonus
                    # A = torch.dot(to_Variable(Vret, cuda) - value, reward_weight_var) \
                    #         - torch.dot(to_Variable(Vret_pay, cuda) - value_pay, cost_weight_var)
                    

                    # print(exploration_term)
                    log_prob_goal = (policies_goal.gather(1, goals) + args.min_prob).log()
                    log_prob_payment = (policies_pay.gather(1, payments) + args.min_prob).log()
                    single_step_policy_goal_loss = -(log_prob_goal * float(A.data.cpu().numpy())).mean(0)
                    policy_goal_loss += single_step_policy_goal_loss
                    single_step_policy_pay_loss = -(log_prob_payment * float(A.data.cpu().numpy())).mean(0)
                    policy_pay_loss += single_step_policy_pay_loss
                    value_loss += MSE_loss(value, to_Variable(Vret, cuda)).mean(-1).mean(0) / 2
                    value_pay_loss += MSE_loss(value_pay, to_Variable(Vret_pay, cuda)).mean(-1).mean(0) / 2
                    entropy_goal_loss += ((policies_goal + args.min_prob).log() * policies_goal).sum(1).mean(0)
                    entropy_pay_loss += ((policies_pay + args.min_prob).log() * policies_pay).sum(1).mean(0)
                    T += 1

                acceptance = on_policy['acceptance'][t]
                # print(acceptance)
                if args.state_prediction and t< len(on_policy['predicted_state'])-1 and on_policy['manager_takes_action']:
                    if on_policy['minds'][t+1] is not None:
                        pred_states = on_policy['predicted_state'][t]
                        gt_states = on_policy['minds'][t+1].detach().clone()
                        state_pred_loss += MSE_loss(pred_states,gt_states).mean()
                if args.reverse and t< len(on_policy['predicted_state'])-1:
                    if on_policy['minds'][t+1] is not None and on_policy['manager_takes_action'][t]==True:
                        mind_t = on_policy['minds'][t]
                        mind_t1 = on_policy['minds'][t+1]
                        pred_actions = self.reverse_model(mind_t,mind_t1)
                        # print(pred_actions
                        # state_pred_loss += MSE_loss(pred_states,gt_states).mean()
                        reward_var = to_Variable(torch.argmax(torch.LongTensor(on_policy['received_rewards'][t]),dim=-1),cuda)
                        # print(reward_var)
                        reverse_loss += NLL_loss(pred_actions,reward_var).mean()
                        reverse_acc += (np.argmax(pred_actions.detach().cpu().numpy(),-1)==reward_var.cpu().numpy()).mean()
                if args.decision_pred:
                    pred_acceptance = on_policy['predicted_acceptance'][t]
                    manager_takes_action = on_policy['manager_takes_action'][t]
                    gt_acceptance_var = to_Variable(torch.LongTensor(acceptance),cuda)
                    if manager_takes_action == True:
                        decision_pred_loss=decision_pred_loss.to(pred_acceptance.device)
                        decision_pred_loss += NLL_loss(pred_acceptance,gt_acceptance_var).mean()
                        # print(pred_acceptance,gt_acceptance_var)
                        decisions_binary = np.argmax(pred_acceptance.cpu().data.numpy(),-1)
                        # print(decisions_binary)
                        # print("decision window",decisions_binary)
                        # print("decision window",gt_acceptance_var)
                        decision_pred_acc += (decisions_binary == gt_acceptance_var.data.cpu().numpy()).mean()
                        
                    else:
                        decisions_binary = list(self.sampler_argmax.sample(np.exp(pred_acceptance.cpu().data.numpy())))
                    # print("non window",decisions_binary)
                    # print("non window",gt_acceptance_var)
                
                
                gt_actions_var = to_Variable(torch.LongTensor(on_policy['gt_actions'][t]), cuda)
                action_pred_loss += NLL_loss(on_policy['pred_policies'][t], gt_actions_var)
                pred_actions = list(self.sampler_argmax.sample(np.exp(on_policy['pred_policies'][t].cpu().data.numpy())))
                
                action_pred_acc += (pred_actions == gt_actions_var.data.cpu().numpy()).sum()
                T_action += len(on_policy['mask'][t])
            # if args.decision_pred and args.decision_predictor_lstm:
            #     decision_pred_loss = decision_pred_loss.to(minds.device)
            #     decision_pred_loss += self.pred_decisions_lstm(self.decision_predictor,on_policy['minds'],on_policy['state_features'],cuda) #def pred_decisions_lstm(self,model,minds,state_embeddings,cuda):
            #     print(decision_pred_loss)
            if self.args.skill_pred or self.args.preference_pred:
                skills,preference = self.env.return_population_stats()
                preference_var = to_Variable(torch.LongTensor(preference),cuda)
                if self.args.sp_stepwise_pred:
                    s_pred = torch.stack([on_policy['pred_skills'][m] for m in range(len(on_policy['pred_skills'][1:])) if m is not None and on_policy['manager_takes_action'][m]],dim=0).to(torch.float32)
                    p_pred = torch.stack([on_policy['pred_skills'][m].transpose(0,1) for m in range(len(on_policy['pred_skills'][1:])) if m is not None and on_policy['manager_takes_action'][m]],dim=0).to(torch.float32)
                    preference_var = preference_var.expand(p_pred.size(0),-1)
                else:
                # s_pred = torch.stack([m for m in on_policy['pred_skills'][1:] if m is not None],dim=0).to(torch.float32)
                # p_pred = torch.stack([m.transpose(0,1) for m in on_policy['pred_preferences'][1:] if m is not None],dim=0).to(torch.float32)
                    s_pred = [m for m in on_policy['pred_skills'] if m is not None][-1]
                    p_pred = [m for m in on_policy['pred_preferences'] if m is not None][-1]
                
                    # print(preference)
    
                    
                    # skills_var = skills_var[None,:,:].expand(s_pred.size(0),-1,-1)
                    # preference_var = preference_var.expand(p_pred.size(0),-1)
                    # print(skills_var)
                    # print(preference_var)
                if self.args.skill_softmax:
                    skills_var = to_Variable(torch.LongTensor(skills),cuda).argmax(-1)
                    
                    if self.args.sp_stepwise_pred:
                        skills_var = skills_var[None,:].expand(s_pred.size(0),-1)
                    
                    skill_loss = NLL_loss(s_pred,skills_var).mean()

                else:
                    skills_var = to_Variable(torch.FloatTensor(skills),cuda)
                    if self.args.sp_stepwise_pred:
                        skills_var = skills_var[None,:,:].expand(s_pred.size(0),-1,-1)
                    skill_loss = BCE_loss(s_pred,skills_var).mean()
                preference_loss = NLL_loss(p_pred,preference_var).mean()
                pref_acc = (np.argmax(p_pred.cpu().data.numpy(),-1) == preference_var.data.cpu().numpy()).mean()
                
                # minds = torch.mean(torch.stack([m for m in on_policy['minds'] if m is not None]),dim=0).to(torch.float32)
                # # print(minds)
                # pred_preferences,pred_skills = self.skill_pref_predictor(minds)
                # # print(pred_skills)
                # skills_var = to_Variable(torch.FloatTensor(skills),cuda)
                # # print(skills_var)
                # preference_var = to_Variable(torch.LongTensor(preference),cuda)
                # skill_loss = BCE_loss(pred_skills,skills_var).sum()

                # preference_loss = NLL_loss(pred_preferences,preference_var).sum()
            else:
                pref_acc = 0
                skill_loss,preference_loss = torch.FloatTensor([0.0]).to(minds.device),torch.FloatTensor([0.0]).to(minds.device)
            # skill_loss, prefernece_loss = self.skill_preference_loss(skills,preference,)
            # skill_pred_loss = 
            policy_goal_loss /= T
            policy_pay_loss /= T
            value_loss /= T
            value_pay_loss /= T
            entropy_goal_loss /= T
            entropy_pay_loss /= T
            action_pred_loss = action_pred_loss.sum() / T_action

            state_pred_loss = state_pred_loss / T_decision
            
            # skill_loss /= T
            # preference_loss /=T
            state_pred_loss_value = state_pred_loss.data.cpu().numpy()
            
            if T_decision>0:
                decision_pred_loss = decision_pred_loss.sum() / T_decision
                reverse_loss = reverse_loss.sum()/T_decision
                decision_pred_acc = decision_pred_acc / T_decision
                reverse_acc /= T_decision
            decision_pred_loss_value = decision_pred_loss.data.cpu().numpy()
            reverse_loss_value = reverse_loss.data.cpu().numpy()
            action_pred_acc = action_pred_acc / T_action
            action_pred_loss_value =  action_pred_loss.data.cpu().numpy()
            # print(action_pred_loss_value)
            # action_pred_loss_value = action_pred_loss.data.cpu().numpy()[0]
            # if args.verbose > 1:
            # print('policy_goal_loss:', policy_goal_loss.data.cpu().numpy())
            # print('policy_p ay_loss:', policy_pay_loss.data.cpu().numpy())
            # print('value_loss:', value_loss.data.cpu().numpy())
            # print('value_pay_loss:', value_pay_loss.data.cpu().numpy())
            # print('entropy_goal_loss:', entropy_goal_loss.data.cpu().numpy())
            # print('entropy_pay_loss:', entropy_pay_loss.data.cpu().numpy())           
            # print('action_pred_loss:', action_pred_loss_value)
            # print('action_pred_acc:', action_pred_acc)

            il_res.append([action_pred_acc,action_pred_loss_value,decision_pred_acc,decision_pred_loss_value,state_pred_loss_value[0]])

            print("action prediction accuracy {}, decision prediction accuracy {}, reverse_accuracy {}".format(action_pred_acc,decision_pred_acc,reverse_acc))
            print("skill prediction loss {}, preference prediction loss {}, pref acc {} ".format(skill_loss.data* self.args.skill_loss_weight,preference_loss.data* self.args.preference_loss_weight,pref_acc))
            print("state prediction loss {} decision prediction loss {} reverse loss {} exploration {} ".format(state_pred_loss_value[0]* self.args.state_loss_weight,decision_pred_loss_value*self.args.decision_loss_weight,reverse_loss_value*self.args.reverse_loss_weight,exploration_term))
            
            
            
            if args.sp_sep_train:
                sp_loss = skill_loss + preference_loss
                sp_loss.backward()
                if (episode_id + 1)%1 == 0:
                    nn.utils.clip_grad_norm_(list(self.skill_pref_predictor.parameters()), self.args.max_gradient_norm, 1)
                    self.optimizer_sp.step()
                    self.optimizer_sp.zero_grad()
            else:
                sp_loss = skill_loss * self.args.skill_pred * self.args.skill_loss_weight + \
                            preference_loss*self.args.preference_pred * self.args.preference_loss_weight
            
            if exploring:
                loss = action_pred_loss * self.args.IL + decision_pred_loss*self.args.decision_pred*self.args.decision_loss_weight + \
                            self.args.state_prediction * state_pred_loss * self.args.state_loss_weight
            else:
                loss = policy_goal_loss + policy_pay_loss + \
                            value_loss + value_pay_loss + \
                            (entropy_goal_loss + entropy_pay_loss) * self.args.entropy_weight + \
                            action_pred_loss * self.args.IL + decision_pred_loss*self.args.decision_pred*self.args.decision_loss_weight + \
                            self.args.state_prediction * state_pred_loss * self.args.state_loss_weight + \
                            reverse_loss*self.args.reverse*self.args.reverse_loss_weight
            if not args.sp_sep_train:
                loss  = loss + sp_loss
            # print("total_loss {}".format(loss.data))
            # # SZ modification: accumulate gradient steps 
            loss.backward()
            # for p in list(self.hist_module.parameters()) + list(self.mind_tracker.parameters()) + list(self.manager_module.parameters())+list(self.skill_pref_predictor.parameters())+list(self.decision_predictor.parameters()):
                
            #     try:
            #         param_norm = p.grad.data.norm(1)
            #         print(p,p.grad,p.size(),param_norm)
            #     except:
            #         print("no grad {}".format(p.size()))
            if (episode_id + 1)%self.args.gradient_accumulate == 0:
                if args.sp_sep_train:
                    nn.utils.clip_grad_norm_(list(self.hist_module.parameters()) + list(self.mind_tracker.parameters()) + list(self.manager_module.parameters())+list(self.decision_predictor.parameters()), 
                                    self.args.max_gradient_norm, 1)
                else:
                    nn.utils.clip_grad_norm_(list(self.hist_module.parameters()) + list(self.mind_tracker.parameters()) + list(self.manager_module.parameters())+list(self.skill_pref_predictor.parameters())+list(self.decision_predictor.parameters()), 
                                    self.args.max_gradient_norm, 1)

                self.optimizer_manager.step()
                self.optimizer_manager.zero_grad()



            # update_network(self.args, 
            #                self.hist_module, self.mind_tracker, self.manager_module, 
            #                policy_goal_loss + policy_pay_loss + \
            #                value_loss + value_pay_loss + \
            #                (entropy_goal_loss + entropy_pay_loss) * args.entropy_weight + \
            #                action_pred_loss * args.IL + decision_pred_loss*args.decision_pred, 
            #                self.optimizer_manager)

            self.sampler_egreedy.update()
            if (episode_id + 1) % 1000 == 0:
                d = os.path.join(self.checkpoint_dir,'hist_{}_train_il.npy'.format(self.allow_history))
                il_res_np = np.array(il_res)
                np.save(d,il_res_np)
            if (episode_id + 1) % 10 == 0:
                end_time = time.time()
                print("training 10 episodes require time {}".format(end_time - start_time))
                start_time = end_time
            if (episode_id + 1) % args.checkpoint_episodes == 0:
                # save network parameters
                self.save_model(self.hist_module,
                                self.checkpoint_dir + "/checkpoint_hist_" + str(episode_id + 1))
                self.save_model(self.mind_tracker, 
                                self.checkpoint_dir + "/checkpoint_mind_" + str(episode_id + 1))   
                self.save_model(self.manager_module,
                                self.checkpoint_dir + "/checkpoint_manager_" + str(episode_id + 1))
                # save woker agents' stats
                pickle.dump({identity: {'nb_commits': agent_stats.nb_commits,
                                        'ave_success': agent_stats.ave_success,
                                        'nb_proposals': agent_stats.nb_proposals,
                                        'ave_commit': agent_stats.ave_commit,
                                        'feat': agent_stats.feat,
                                        'nb_episodes': nb_episodes} \
                                    for identity, agent_stats in self.worker_stats.items()},
                        open(self.checkpoint_dir + '/worker_stats_{}.pik'.format(episode_id + 1), 'wb'), 
                        protocol=pickle.HIGHEST_PROTOCOL)
                # save population info
                self.env.save_population(self.checkpoint_dir + '/pop_{}.pik'.format(episode_id + 1))
            if (episode_id + 1) % 1000 == 0:
                pickle.dump({'cumulative_rewards':cumulative_rewards, 'cumulative_costs':cumulative_costs},
                            open(self.record_dir + '/cumulative_rewards.pik', 'wb'),
                            protocol=pickle.HIGHEST_PROTOCOL)
            if (episode_id + 1) % args.test_window == 0:
                ave_gain,std_gain = self.test(-1)
                ave_train_gain = np.mean(train_recs)
                std_train_gain = np.std(train_recs)
                train_recs = []
                res.append([episode_id,ave_gain,std_gain,ave_train_gain,std_train_gain])
                
            if (episode_id + 1) % 2*args.test_window == 0:
                res_np = np.array(res)
                # if args.allow_history:
                #     s = 'allow_history'
                # else: s = 'no_history'
                np.save(os.path.join(self.checkpoint_dir,"records.npy"),res_np)
                
    def test(self, checkpoint=0,nb_episodes=100,**kwargs):
        """test the model"""
        nb_episodes = nb_episodes
        self.hist_module.eval()
        self.mind_tracker.eval()
        self.manager_module.eval()
        args = self.args
        if checkpoint and checkpoint!=-1:
            self.load_model(self.hist_module, self.checkpoint_dir + '/checkpoint_hist_' + str(checkpoint))
            self.load_model(self.mind_tracker, self.checkpoint_dir + '/checkpoint_mind_' + str(checkpoint))
            self.load_model(self.manager_module, self.checkpoint_dir + '/checkpoint_manager_' + str(checkpoint))

            # load agent stats
            data = pickle.load(open(self.checkpoint_dir + '/worker_stats_{}.pik'.format(checkpoint), 'rb'))
            for identity, agent_stats in data.items():
                self.worker_stats[identity] = WorkerStats(self.env.nb_goal_types, self.env.nb_pay_types, self.args.window_size,
                                                       self.args.max_episode_length, self.args.lr_stats) 
                self.worker_stats[identity].set_stats(agent_stats['nb_commits'], agent_stats['ave_success'], 
                                                   agent_stats['nb_proposals'], agent_stats['ave_commit'], 
                                                   agent_stats['feat'], agent_stats['nb_episodes'])
            # load population if reusing old populuation
            self.env.load_population(self.checkpoint_dir + '/pop_{}.pik'.format(checkpoint))
        elif checkpoint == -1:
            print("Testing during training")
            # Set test attributes to be the same as training
            train_max_nb_resources = getattr(args,'max_nb_resources',4)
            train_max_nb_agents = getattr(args,'max_nb_agents',4)
            
            setattr(args,'test_max_nb_resources',train_max_nb_resources)
            setattr(args,'test_max_nb_agents',train_max_nb_agents)
        else:
            raise ValueError('Please specify a valid checkpoint!')
        self.sampler_egreedy.set_zero()
        self.sampler_exp.set_zero()           

        manager_gain_list = [0] * nb_episodes
        steps_list = [0] * nb_episodes

        for episode_id in range(nb_episodes):
            self.episode_id = episode_id
            on_policy, c_r_all, c_c_all,minds,_ = self.rollout(nb_resources=args.max_nb_resources, 
                                                       nb_agents=args.test_max_nb_agents, 
                                                       verbose=args.verbose,
                                                       test=True)
            manager_reward = self.env.get_manager_reward(c_r_all)
            manager_cost = self.env.get_manager_cost(c_c_all)
            manager_gain = manager_reward - manager_cost
            manager_gain_list[episode_id] = manager_gain
            print("Testing episode: #{} steps: {} reward: {} manager_gain: {} manager_reward: {} manager_cost: {}".format(episode_id, self.env.steps, c_r_all, manager_gain, manager_reward, manager_cost))
            steps_list[episode_id] = self.env.steps

        ave_gain = sum(manager_gain_list) / nb_episodes
        std_gain = np.std(manager_gain_list)
        print('average reward:', ave_gain)
        print('std dev of reward:', std_gain)
        ave_steps = sum(steps_list) / nb_episodes
        print('average steps:', ave_steps)
        return ave_gain,std_gain
    # TODO: Implement a new population to be used to perform testing along training


    def test_new_population(self, checkpoint=0):
        """test the model on a new and changing population"""
        nb_episodes = 10000
        self.hist_module.eval()
        self.mind_tracker.eval()
        self.manager_module.eval()
        args = self.args
        if checkpoint:
            self.load_model(self.hist_module, self.checkpoint_dir + '/checkpoint_hist_' + str(checkpoint))
            self.load_model(self.mind_tracker, self.checkpoint_dir + '/checkpoint_mind_' + str(checkpoint))
            self.load_model(self.manager_module, self.checkpoint_dir + '/checkpoint_manager_' + str(checkpoint))
        else:
            raise ValueError('Please specify a valid checkpoint!')
        self.sampler_egreedy.set_zero()
        self.sampler_exp.set_zero()

        cumulative_rewards, cumulative_costs = [], []
        manager_gain_list = [0] * nb_episodes
        steps_list = [0] * nb_episodes

        self.env.generate_population(population_size=args.test_pop_size)
        nb_new_agents = int(args.test_pop_size * args.test_update_pct)

        for episode_id in range(nb_episodes):
            self.episode_id = episode_id
            on_policy, c_r_all, c_c_all,minds,_ = self.rollout(nb_resources=args.max_nb_resources, 
                                                       nb_agents=args.test_max_nb_agents, 
                                                       verbose=args.verbose,
                                                       test=True)
            cumulative_rewards.append(c_r_all)
            cumulative_costs.append(c_c_all)
            manager_reward = self.env.get_manager_reward(c_r_all)
            manager_cost = self.env.get_manager_cost(c_c_all)
            manager_gain = manager_reward - manager_cost
            manager_gain_list[episode_id] = manager_gain
            print("Testing episode: #{} steps: {} reward: {} manager_gain: {} manager_reward: {} manager_cost: {}".\
                  format(episode_id, self.env.steps, c_r_all, manager_gain, manager_reward, manager_cost))
            steps_list[episode_id] = self.env.steps
            # replacing old agents with new ones periodically
            if (episode_id + 1) % args.test_update_freq == 0:
                identities = random.sample(range(args.test_pop_size), nb_new_agents)
                for identity in identities:
                    self.worker_stats[identity].reset_stats()
        pickle.dump({'cumulative_rewards':cumulative_rewards, 'cumulative_costs':cumulative_costs},
                    open(self.record_dir + '/test_popsize{}_eps{}_freq{}_change{}_cumulative_rewards.pik'.\
                         format(args.test_pop_size, args.eps_episodes, args.test_update_freq, args.test_update_pct), 'wb'),
                    protocol=pickle.HIGHEST_PROTOCOL)

        ave_gain = sum(manager_gain_list) / nb_episodes
        print('average reward:', ave_gain)
        ave_steps = sum(steps_list) / nb_episodes
        print('average steps:', ave_steps)
    def pred_decisions_lstm(self,model,minds,state_embeddings,cuda): #self.pred_decisions_lstm(self.decision_predictor,minds,hidden_mind,on_policy['minds'],on_policy['state_features'],cuda)
        minds = torch.stack(minds).detach()
        state_embeddings = torch.stack(state_embeddings)
        results = model(minds)
        loss_func = nn.MSELoss().cuda()
        # print(results[:-1].view(-1))
        # print(state_embeddings[1:].view(-1))
        mse_loss = loss_func(results[:-1].view(-1),state_embeddings[1:].view(-1))
        # print(mse_loss)
        return mse_loss
    # def pred_decisions_lstm(self,model,minds,hidden_mind,action_mask,rewards,all_acceptance,state_embeddings,cuda):
    #     acceptances = torch.stack([to_Variable(torch.LongTensor(acceptance),cuda) for (has_contract,acceptance) in zip(action_mask,all_acceptance) if has_contract])
    #     contracts = torch.stack([to_Variable(torch.FloatTensor(reward),cuda) for (has_contract,reward) in zip(action_mask,rewards) if has_contract])
    #     print(acceptances.size())
    #     print(contracts.size())
    #     results = model(hidden_mind[0],hidden_mind[1],contracts,state_embeddings)
    #     results = torch.stack(results).to(hidden_mind[0].device)
    #     print(results.size())
    #     loss_func = nn.NLLLoss()
    #     loss = loss_func(F.log_softmax(results.view(-1,results.size(-1)),dim=-1),acceptances.view(-1))
    #     # print(loss)
    #     return loss
        #self.decision_predictor,minds,hidden_mind,on_policy['manager_takes_action'],on_policy['acceptance']
    
    def _create_hidden_states(self, n):
        if self.args.lstm_mind:
            cuda = self.args.cuda
            hx_mind = to_Variable(torch.zeros(n, self.args.mind_dim), cuda)
            cx_mind = to_Variable(torch.zeros(n, self.args.mind_dim), cuda)
            hx_hist = to_Variable(torch.zeros(n, self.args.hist_dim), cuda)
            cx_hist = to_Variable(torch.zeros(n, self.args.hist_dim), cuda)
        if self.args.decision_predictor_lstm:
            hx_decision = to_Variable(torch.zeros(n, self.args.pmt_emb_dim+self.args.mind_dim), cuda)
            cx_decision = to_Variable(torch.zeros(n, self.args.pmt_emb_dim+self.args.mind_dim), cuda)
        if self.args.state_prediction:
            hx_state = to_Variable(torch.zeros(n, self.args.pmt_emb_dim+self.args.mind_dim), cuda)
            cx_state = to_Variable(torch.zeros(n, self.args.pmt_emb_dim+self.args.mind_dim), cuda)
        if self.args.lstm_skill_pref:
            hx_skill = to_Variable(torch.zeros(n, self.args.mind_dim), cuda)
            cx_skill = to_Variable(torch.zeros(n, self.args.mind_dim), cuda)

        hidden_mind = (hx_mind, cx_mind) if self.args.lstm_mind else None
        hidden_hist = (hx_hist, cx_hist) if (self.args.lstm_hist and self.args.lstm_mind) else None
        hidden_decision = (hx_decision,cx_decision) if self.args.decision_predictor_lstm else None
        hidden_state = (hx_state,cx_state) if self.args.state_prediction else None
        hidden_skill = (hx_skill,cx_skill) if self.args.lstm_skill_pref else None

        return hidden_mind, hidden_hist,hidden_decision,hidden_state,hidden_skill
    # def _create_hidden_states(self, n):
    #     if self.args.lstm_mind:
    #         cuda = self.args.cuda
    #         hx_mind = to_Variable(torch.zeros(n, self.args.mind_dim), cuda)
    #         cx_mind = to_Variable(torch.zeros(n, self.args.mind_dim), cuda)
    #         hx_hist = to_Variable(torch.zeros(n, self.args.hist_dim), cuda)
    #         cx_hist = to_Variable(torch.zeros(n, self.args.hist_dim), cuda)
    #     hidden_mind = (hx_mind, cx_mind) if self.args.lstm_mind else None
    #     hidden_hist = (hx_hist, cx_hist) if (self.args.lstm_hist and self.args.lstm_mind) else None
    #     return hidden_mind, hidden_hist


    def _break_chain(self, hidden_state):
        """break the BPTT chain"""
        if hidden_state:
            return (Variable(hidden_state[0].data), Variable(hidden_state[1].data))
        else:
            return None


    def save_model(self, model, path):
        """save trained model parameters"""
        torch.save(model.state_dict(), path)


    def load_model(self, model, path, avoid = None):
        """load trained model parameters"""
        state_dict = dict(torch.load(path))
        if avoid is not None:
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(avoid)}
            model_dict = model.state_dict()
            model_dict.update(state_dict)
            model.load_state_dict(model_dict)
        else:
            model.load_state_dict(state_dict)

    # def update_network(self,args, hist_model, ind_model, global_model, loss, optimizer):
    #     """update network parameters"""
        
    #     loss.backward()

    #     nn.utils.clip_grad_norm(list(hist_model.parameters()) + list(ind_model.parameters()) + list(global_model.parameters()), 
    #                             args.max_gradient_norm, 1)
    #     optimizer.step()
    #     optimizer.zero_grad()

