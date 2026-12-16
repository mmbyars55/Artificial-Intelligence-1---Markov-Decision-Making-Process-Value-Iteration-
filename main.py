
import sys
import math

# NOTE THAT THESE TRY EXCEPTS ARE ONLY ADDED SO THAT YOU KNOW
# THAT YOU MUST INSTALL THESE LIBRARIES IF YOU DON"T ALREADY HAVE THEM

try:
    from tutorial import generate_random_policy, run_one_experiment, display_policy
except:
    print("Used functions from tutorial by importing them.")
    print("Please keep tutorial in the zip file.")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
except:
    print("Need matplotlib.pyplot installed as plt.")
    print("Needed to create histogram.")
    sys.exit(1)

try:
    import gymnasium as gym
except:
    print("The gymnasium library is not installed!")
    print("Please install gymnasium in your python environment using:")
    print("\tpip install gymnasium")
    sys.exit(1)

try:
    import numpy as np
except:
    print("The numpy library is not installed!")
    print("Please install numpy in your python environment using:")
    print("\tpip install numpy")
    sys.exit(1)


def part_one():
    env = gym.make('FrozenLake-v1', desc=None, map_name="8x8", is_slippery=True, render_mode="ansi")
    total_actions= env.action_space.n
    total_spaces= env.observation_space.n
    policy_1= generate_random_policy(total_actions,total_spaces,1)
    policy_2= generate_random_policy(total_actions,total_spaces,2)
    policy_3= generate_random_policy(total_actions,total_spaces,3)
    policy_4= generate_random_policy(total_actions,total_spaces,4)
    policy_5= generate_random_policy(total_actions,total_spaces,5)
    policy_6= generate_random_policy(total_actions,total_spaces,6)
    policy_7= generate_random_policy(total_actions,total_spaces,7)
    policy_8= generate_random_policy(total_actions,total_spaces,8)
    policy_9= generate_random_policy(total_actions,total_spaces,9)
    policy_10= generate_random_policy(total_actions,total_spaces,10)

    policy_dict={1:{"policy":policy_1}, 
                 2:{"policy":policy_2}, 
                 3:{"policy":policy_3}, 
                 4:{"policy":policy_4}, 
                 5:{"policy":policy_5}, 
                 6:{"policy":policy_6}, 
                 7:{"policy":policy_7}, 
                 8:{"policy":policy_8}, 
                 9:{"policy":policy_9}, 
                 10:{"policy":policy_10}}
    for policy in range(1,11):
        goal_list=[]
        steps_per_goal_list=[]
        for iteration in range(0,100):
            experiment=run_one_experiment(env, policy_dict[policy]["policy"], 10000, display=False)
            goal_list.append(experiment[0])
            if experiment[0]>0:
                steps_per_goal_list.append(experiment[3]/experiment[0])
        policy_dict[policy]["goals average"]= np.mean(goal_list)
        policy_dict[policy]["spg average"]= np.mean(steps_per_goal_list)
        policy_dict[policy]["goals list"]= goal_list
        policy_dict[policy]["spg list"]= steps_per_goal_list
        policy_dict[policy]["goals std"]= np.std(goal_list)
        policy_dict[policy]["spg std"]=np.std(steps_per_goal_list)

    goal_average_list=[]

    for seed in range(1,11):
       goal_average_list.append((policy_dict[seed]["goals average"], seed))

    top_policy_avg_list=[]

    top= max(goal_average_list)

    top_policy_avg_list.append(goal_average_list.pop(goal_average_list.index(top)))

    top= max(goal_average_list)
    
    top_policy_avg_list.append(goal_average_list.pop(goal_average_list.index(top)))

    top_policy_list=[]
    for tpl in top_policy_avg_list:
        top_policy_list.append(tpl[1])

    for seed in top_policy_list:
        print(f"policy_{seed}:")
        print(display_policy(policy_dict[seed]["policy"],total_spaces))
        plt.hist(policy_dict[seed]["goals list"], density=True)
        plt.title(
            "Density Histogram of the Number of Episodes\n"
            "(out of 10,000) Reaching the Goal State\n\n"
            f"policy_{seed} (seed={seed})\n"
            f"Mean: {policy_dict[seed]['goals average']:.2f}, std:{policy_dict[seed]['goals std']:.2f}, mean#steps:{policy_dict[seed]['spg average']:.1f}")
        plt.tight_layout()
        plt.savefig(f"policy_seed_{seed}.png")
        plt.show()
    


def part_two():
    env = gym.make('FrozenLake-v1', desc=None, map_name="8x8", is_slippery=True, render_mode="ansi")
    total_actions= env.action_space.n
    total_spaces= env.observation_space.n
    v= np.zeros(total_spaces)
    theta=1e-8
    P= env.get_wrapper_attr("P")
    gamma=1
    optimal_policy=np.zeros(total_spaces, dtype=int)
#while loop to tell when to stop the value iteration.
#once the max change of v(s) is less than theta (1e-8) 
#then it will stop
    while True:
        delta=0
        #iterate over all of the spaces 0 to 63 in the obs space
        #set up to iterate through p to access prob table.
        #set eutility=0. This will be the "best utility" a state can obtain from an action (v(s))
        #will accumulate in next for loop to get q
        #keeps track of the current v[s] to get delta
        for s in range(total_spaces):
            old= v[s]
            eutility=0
            #iterate through each action.
            #set up to obtain Q by iterating through prob table
            for a in range(total_actions):
                #iterate through each tuple and sum up the expected
                #utilities of each possiblity.
                #this gets you the expected utility of doing action a. aka (q(s,a))
                neutility=0
                for prob, next_s, reward, terminated in P[s][a]:
                    neutility+= prob*(reward +(gamma*v[next_s]))
                #if the action's utility is greater than the current best action's utility, 
                #set the best action to the current action's utility
                if neutility>=eutility:
                    eutility=neutility
            v[s]=eutility
            #obtain the new delta and see if its bigger than the old delta
            #if delta is less than theta, break the loop. It means v(s) is converging to a 
            #value and is not changing much for each new iteration
            ndelta=max(v[s], old)- min(v[s],old)
            delta= max(delta,ndelta)
        if delta< theta:
            break

    #policy extraction. Essentially the same as the loop before. Instead of converging v(s),
    # run through the for loop once. Get the best action, by checking which action obtains the 
    # best expected utility. Then add that action to the policy.
    for s in range(total_spaces):
        best_action=0
        best_eutility=0
        for a in range(total_actions):
            Qeutility=0
            for prob, next_s, reward, terminated in P[s][a]:
                Qeutility+= prob*(reward +(gamma*v[next_s]))
            if Qeutility>best_eutility:
                best_eutility=Qeutility
                best_action=a
        optimal_policy[s]=best_action

    print("Converged V:")
    print(display_policy(np.round(v,3), total_spaces))

    print("Optimal Policy:")
    print(display_policy(optimal_policy,total_spaces))

    #This is the same from part 1. Create a dict to keep track of the need statistics.
    #run 100 experiments, 10,000 epsiodes per experiment. after each experiment add the 
    #stats to the lists.
    #compute statistics with np
    optimal_policy_dict={}

    goal_list=[]
    steps_per_goal_list=[]
    for iteration in range(0,100):
        experiment=run_one_experiment(env, optimal_policy, 10000, display=False)
        goal_list.append(experiment[0])
        if experiment[0]>0:
            steps_per_goal_list.append(experiment[3]/experiment[0])
    optimal_policy_dict["goals average"]= np.mean(goal_list)
    optimal_policy_dict["spg average"]= np.mean(steps_per_goal_list)
    optimal_policy_dict["goals list"]= goal_list
    optimal_policy_dict["spg list"]= steps_per_goal_list
    optimal_policy_dict["goals std"]= np.std(goal_list)
    optimal_policy_dict["spg std"]=np.std(steps_per_goal_list)

    #histogram creation using matplotlib
    plt.hist(optimal_policy_dict["goals list"], density=True)
    plt.title("Density Histogram of the Number of Episodes\n"
              "(out of 10,000) Reaching the Goal State\n\n"
              "Optimal Policy\n"
              f"Mean: {optimal_policy_dict['goals average']:.2f}, std:{optimal_policy_dict['goals std']:.2f}, mean#steps:{optimal_policy_dict['spg average']:.1f}")
    plt.tight_layout()
    plt.savefig("optimal_policy.png")
    plt.show()




                
    pass


def main():
    
    part_one()
    part_two()


if __name__ == "__main__":
    main()

