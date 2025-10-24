# Copyright (c) 2023 Michael Hu.
# This code is part of the book "The Art of Reinforcement Learning: Fundamentals, Mathematics, and Implementation with Python.".
# This project is released under the MIT License.
# See the accompanying LICENSE file for details.


"""Evaluate different model's performance on Go by playing some matches."""
from absl import flags
import os
import sys
import re
from collections import OrderedDict
import logging
import multiprocessing as mp
from itertools import combinations
import numpy as np


import torch

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

FLAGS = flags.FLAGS
flags.DEFINE_integer('board_size', 5, 'Board size for Go.')
flags.DEFINE_float('komi', 1.5, 'Komi rule for Go.')
flags.DEFINE_integer(
    'num_stack',
    8,
    'Stack N previous states, the state is an image of N x 2 + 1 binary planes.',
)

flags.DEFINE_integer('num_res_blocks', 9, 'Number of residual blocks in the neural network.')
flags.DEFINE_integer('num_filters', 64, 'Number of filters for the conv2d layers in the neural network.')
flags.DEFINE_integer(
    'num_fc_units',
    64,
    'Number of hidden units in the linear layer of the neural network.',
)

flags.DEFINE_string(
    'ckpt_folder',
    './snellius_5x5_networks_15min-3_hours/',
    'checkpoint folder for players.',
)

flags.DEFINE_integer('num_simulations', 50, 'Number of iterations per MCTS search.')
flags.DEFINE_integer(
    'num_parallel',
    8,
    'Number of leaves to collect before using the neural network to evaluate the positions during MCTS search, 1 means no parallel search.',
)

flags.DEFINE_float('c_puct_base', 19652, 'Exploration constants balancing priors vs. search values.')
flags.DEFINE_float('c_puct_init', 1.25, 'Exploration constants balancing priors vs. search values.')

flags.DEFINE_integer('num_games', 4, '')

flags.DEFINE_integer('num_processes', 4, 'Run the games using multiple child processes')

flags.DEFINE_string(
    'save_match_dir',
    './snellius_5x5_networks_15min-3_hours/elo_updates',
    'Path to save statistics and game record in sgf format.',
)

flags.DEFINE_integer('seed', 1, 'Seed the runtime.')

flags.register_validator('num_games', lambda x: x >= 1)

# Initialize flags
FLAGS(sys.argv)

os.environ['BOARD_SIZE'] = str(FLAGS.board_size)

from alpha_zero.envs.go import GoEnv
from alpha_zero.core.network import AlphaZeroNet
from alpha_zero.core.pipeline import create_mcts_player, set_seed, disable_auto_grad, maybe_create_dir
from alpha_zero.utils.util import create_logger, get_time_stamp
from alpha_zero.utils.csv_writer import CsvWriter


def load_checkpoint_for_net(network, ckpt_file, device):
    if ckpt_file and os.path.isfile(ckpt_file):
        loaded_state = torch.load(ckpt_file, map_location=torch.device(device))
        network.load_state_dict(loaded_state['network'])
    else:
        logging.warning(f'Invalid checkpoint file "{ckpt_file}"')


def mcts_player_builder(network, ckpt_file, device):
    network = network.to(device)
    disable_auto_grad(network)
    load_checkpoint_for_net(network, ckpt_file, device)
    network.eval()

    return create_mcts_player(
        network=network,
        device=device,
        num_simulations=FLAGS.num_simulations,
        num_parallel=FLAGS.num_parallel,
        root_noise=False,
        deterministic=False,
    )


def play_one_match(
    id,
    sgf_dir,
    env,
    black_network,
    white_network,
    black_ckpt,
    white_ckpt,
    device,
    c_puct_base,
    c_puct_init,
):
    p1_wins = 0
    p2_wins = 0

    p1_player = mcts_player_builder(black_network, black_ckpt, device)
    p2_player = mcts_player_builder(white_network, white_ckpt, device)

    _ = env.reset()
    while True:
        if env.to_play == env.black_player:
            active_player = p1_player
        else:
            active_player = p2_player
        move, *_ = active_player(env, None, c_puct_base, c_puct_init)
        _, _, done, _ = env.step(move)
        if done:
            break
    
    if re.match(r'B\+', env.get_result_string(), re.IGNORECASE):
        p1_wins += 1
    elif re.match(r'W\+', env.get_result_string(), re.IGNORECASE):
        p2_wins += 1
    
    _ = env.reset()
    while True:
        if env.to_play == env.black_player:
            active_player = p2_player
        else:
            active_player = p1_player
        move, *_ = active_player(env, None, c_puct_base, c_puct_init)
        _, _, done, _ = env.step(move)
        if done:
            break
    
    if re.match(r'B\+', env.get_result_string(), re.IGNORECASE):
        p2_wins += 1
    elif re.match(r'W\+', env.get_result_string(), re.IGNORECASE):
        p1_wins += 1


    return {
        'datetime': get_time_stamp(),
        'black': black_ckpt,
        'white': white_ckpt,
        'game': id,
        'game_result': (p1_wins,p2_wins),
        'game_length': env.steps,
    }

def play_match_wrapper(args):
    return play_one_match(*args)


def main():
    all_networks = []
    for file in os.listdir(FLAGS.ckpt_folder):
        if file.endswith(".ckpt"):
            all_networks.append(file)

    all_matches = list(combinations(all_networks,2))
    
    np.random.shuffle(all_matches)

    print(all_matches)
    
    elo_list = {}
    elo_update = {}
    wins = {}
    games = {}
    for network in all_networks:
        elo_list[network]=1000
        elo_update[network]=0
        wins[network]=0
        games[network]=0

    
 
    print(all_networks)
    print(elo_list)
    print(elo_update)
    print(wins)
    print(games)

    set_seed(FLAGS.seed)

    maybe_create_dir(FLAGS.save_match_dir)
    writer = open(os.path.join(FLAGS.save_match_dir, 'elo.txt'), "w")

    logger = create_logger()
    runtime_device = 'cpu'
    if torch.cuda.is_available():
        runtime_device = 'cuda'
    elif torch.backends.mps.is_available():
        runtime_device = 'mps'

    def env_builder():
        return GoEnv(komi=FLAGS.komi, num_stack=FLAGS.num_stack)
    count = 0
    
    for i in range(5):
        for match in all_matches:
            count += 1
            p1, p2 = match

            p1_name = FLAGS.ckpt_folder + p1
            p2_name = FLAGS.ckpt_folder + p2
            print(p1, p2)
            print(p1_name, p2_name)

            eval_env = env_builder()
            input_shape = eval_env.observation_space.shape
            num_actions = eval_env.action_space.n

            p1_blocks = int(p1[0])
            p2_blocks = int(p2[0])

            p1_network = AlphaZeroNet(
                input_shape,
                num_actions,
                p1_blocks,
                FLAGS.num_filters,
                FLAGS.num_fc_units,
            )
            p2_network = AlphaZeroNet(
                input_shape,
                num_actions,
                p2_blocks,
                FLAGS.num_filters,
                FLAGS.num_fc_units,
            )

            p1_won = 0
            p2_won = 0

            # logger.info(f'Black: "{black_name}"')
            # logger.info(f'White: "{white_name}"')

            #calculate expected outcome
            rating_p1 = elo_list[p1]
            rating_p2 = elo_list[p2]

            ex_p1 = (1/(1+np.power(10,(rating_p2-rating_p1)/400))*FLAGS.num_games*2)
            ex_p2 = (1/(1+np.power(10,(rating_p1-rating_p2)/400))*FLAGS.num_games*2)


            print("Game ", count, ":")
            print(f'Player 1: "{p1}"')
            print(f'Player 2: "{p2}"')
            print("Expected outcome Player 1: ", ex_p1)
            print("Expected outcome Player 2: ", ex_p2)
            
            process_args = [
                (
                    i,
                    FLAGS.save_match_dir,
                    env_builder(),
                    p1_network,
                    p2_network,
                    p1_name,
                    p2_name,
                    runtime_device,
                    FLAGS.c_puct_base,
                    FLAGS.c_puct_init,
                )
                for i in range(FLAGS.num_games)
            ]

            # logger.info(f'Starting to play {FLAGS.num_games} games, this will take some time...')
            with mp.Pool(processes=FLAGS.num_processes) as pool:
                result = pool.map_async(play_match_wrapper, process_args)
                stats = result.get()
                stats = sorted(stats, key=lambda x: x['game'])

            for item in stats:
                # writer.write(OrderedDict((n, v) for n, v in item.items()))
                #if black won, update elo with black win
                for _ in range(item['game_result'][0]):
                    p1_won += 1
                for _ in range(item['game_result'][1]):
                    p2_won += 1

            # writer.close()
            # logger.info(f'Total games {FLAGS.num_games}, black won {black_won}, white won {white_won}')

            print(f'Total games {FLAGS.num_games*2}, Player 1 won {p1_won}, Player 2 won {p2_won}')
            diff_p1 = p1_won - ex_p1
            diff_p2 = p2_won - ex_p2

            print("Actual - Expected outcome Player 1: ", diff_p1)
            print("Actual - Expected outcome Player 2: ", diff_p2)

            elo_update[p1] += diff_p1
            elo_update[p2] += diff_p2

            wins[p1] += p1_won
            wins[p2] += p2_won

            games[p1] += FLAGS.num_games*2
            games[p2] += FLAGS.num_games*2

            print(elo_list)
            print(elo_update)
            print(wins)
            print(games)

        for key in elo_list.keys():
            elo_list[key] += 20 * elo_update[key]

        
        writer.write("ELO update after " + str(FLAGS.num_games*2*(i+1)) + " games vs everyone:\n")
        writer.write(str(elo_list)+"\n")
        writer.write(str(elo_update)+"\n\n")
        writer.write(str(wins)+"\n")
        writer.write(str(games)+"\n\n")
        print("ELO update after", FLAGS.num_games*2*(i+1),"games vs everyone:")
        print(elo_list)
        print(elo_update)
        print(wins)
        print(games)
        for network in all_networks:
            elo_update[network] = 0
    
    writer.close()


if __name__ == '__main__':
    # Set multiprocessing start mode
    mp.set_start_method('spawn')
    main()
