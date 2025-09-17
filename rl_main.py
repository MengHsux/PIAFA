D4RL_SUPPRESS_IMPORT_ERROR = 1
import matplotlib.pyplot as plt
import numpy as np
import argparse
import random
from rlserver import RLFedServer
import torch
import d4rl
import gym


def main(datasets, num_users, num_users_per_round, batch_size, alpha_0, alpha_1, alpha_2, local_epochs, global_iters,
         dataset_size, seed, temp_a, temp_c, decay_rate, gpu_index_1, gpu_index_2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    server = RLFedServer(datasets, num_users, num_users_per_round, batch_size, alpha_0, alpha_1, alpha_2, local_epochs,
                         global_iters, dataset_size, seed, temp_a, temp_c, decay_rate, gpu_index_1, gpu_index_2)
    server.train()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-1", type=str, default="halfcheetah-expert-v2")
    parser.add_argument("--env-2", type=str, default="halfcheetah-medium-v2")
    parser.add_argument("--n-clients", type=int, default=20)
    parser.add_argument("--ncpr", type=int, default=10, help="Number of clients per round")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--alpha-0", type=float, default=1.0)  # Prox to fed policy
    parser.add_argument("--alpha-1", type=float, default=0.0)  # Prox of critic
    parser.add_argument("--alpha-2", type=float, default=1.0)  # Prox to prev policy
    parser.add_argument("--local-epochs", type=int, default=20)
    parser.add_argument("--n-rounds", type=int, default=1000)
    parser.add_argument("--dataset-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--temp-a", type=float, default=0.1)
    parser.add_argument("--temp-c", type=float, default=0.1)
    parser.add_argument("--decay-rate", type=float, default=0.995)
    parser.add_argument("--gpu-index-1", type=int, default=0)
    parser.add_argument("--gpu-index-2", type=int, default=0)
    args = parser.parse_args()

    datasets = [args.env_1, args.env_2]
    main(
        datasets=datasets,
        num_users=args.n_clients,
        num_users_per_round=args.ncpr,
        batch_size=args.batch_size,
        alpha_0=args.alpha_0,
        alpha_1=args.alpha_1,
        alpha_2=args.alpha_2,
        local_epochs=args.local_epochs,
        global_iters=args.n_rounds,
        dataset_size=args.dataset_size,
        seed=args.seed,
        temp_a=args.temp_a,
        temp_c=args.temp_c,
        decay_rate=args.decay_rate,
        gpu_index_1=args.gpu_index_1,
        gpu_index_2=args.gpu_index_2
    )
