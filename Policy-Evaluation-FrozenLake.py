import gymnasium as gym
import numpy as np
import time

env=gym.make("FrozenLake-v1", render_mode="human")

nS=16
nA=4
random_policy=np.ones((nS,nA))/nA
gamma=0.99
theta=1e-10

def policy_evaluation(policy):
    prev_V=np.zeros(nS)
   
    while True:
        delta=0
        
        V=np.zeros(nS)

        for state in range(nS):
            for action in range(nA):
                for prob,next_state,reward,_ in env.unwrapped.P[state][action]:
                    V[state] += prob*random_policy[state][action]*(reward + gamma*prev_V[next_state])

        delta=np.max(np.abs(V-prev_V))
        if delta < theta:
            break
        prev_V=np.copy(V)

    return V

def policy_improvement(V):
    policy=np.zeros((nS,nA))
    q=np.zeros((nS,nA))
    for state in range(nS):
        for action in range(nA):
            for prob,next_state,reward,_ in env.unwrapped.P[state][action]:
                q[state][action] += prob*(reward + gamma*V[next_state])

    max_index=np.argmax(q,axis=1)
    for i,optimal_action in enumerate(max_index):
        policy[i][optimal_action]=1
    return policy
    
def policy_iteration(policy):
    old_policy=policy
    iteration=0

    while True:
       V=policy_evaluation(policy)
       policy=policy_improvement(V)

       iteration +=1
       comparison=(old_policy==policy)

       if comparison.all()==True:
           break
       old_policy=policy
    return policy,iteration

def value_iteration():
    policy=np.zeros((nS,nA))
    prev_V=np.zeros((nS,1))
    iteration=0

    while True:
        iteration+=1
        Q=np.zeros((nS,nA))

        for state in range(nS):
            for action in range(nA):
                for prob,next_state,reward,_ in env.unwrapped.P[state][action]:
                    Q[state][action] += prob*(reward + gamma*prev_V[next_state])

        V=np.max(Q,axis=1)
        if np.max(np.abs(prev_V - V)) < theta:
            break

        prev_V=V

    max_index=np.argmax(Q,axis=1) 

    for i , optimal_action in enumerate(max_index):
        policy[i][optimal_action]=1

    return policy,iteration                   


start=time.time()
optimal_policy,iteration=policy_iteration(random_policy)
end=time.time()
print(optimal_policy)
print(f'converge at:{iteration}')
print(f'time:{end-start:.2f}s')