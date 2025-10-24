'''Transform network form small board to larger boards'''
from absl import flags
import os
import sys
import torch

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

FLAGS = flags.FLAGS

flags.DEFINE_integer('small_board_size', 5, 'Board size for small Go board.')
flags.DEFINE_float('small_komi', 1.5, 'Komi rule for small Go board.')
flags.DEFINE_integer('large_board_size', 9, 'Board size for large Go board.')
flags.DEFINE_float('large_komi', 7.5, 'Komi rule for large Go board.')
flags.DEFINE_integer(
    'num_stack',
    8,
    'Stack N previous states, the state is an image of N x 2 + 1 binary planes.',
)

# Test version by Koen Oppenhuis
flags.DEFINE_integer('num_res_blocks', 9, 'Number of residual blocks in the small neural network.')
flags.DEFINE_integer('num_filters', 64, 'Number of filters for the conv2d layers in the neural network.')
flags.DEFINE_integer(
    'num_fc_units',
    64,
    'Number of hidden units in the linear layer of the neural network.',
)

flags.DEFINE_string(
    'ckpt',
    './snellius_results/5x5_9blocks_64width/checkpoints/training_steps_21000.ckpt',
    'Load the checkpoint file for black player.',
)

flags.DEFINE_integer('seed', 1, 'Seed the runtime.')

# Initialize flags
FLAGS(sys.argv)

os.environ['BOARD_SIZE'] = str(FLAGS.large_board_size)

from alpha_zero.envs.go import GoEnv
from alpha_zero.envs.gui import BoardGameGui
from alpha_zero.core.network import AlphaZeroNet
from alpha_zero.core.pipeline import create_mcts_player, set_seed, disable_auto_grad
from alpha_zero.utils.util import create_logger


def main():
    set_seed(FLAGS.seed)
    logger = create_logger()

    runtime_device = 'cpu'
    if torch.cuda.is_available():
        runtime_device = 'cuda'
    elif torch.backends.mps.is_available():
        runtime_device = 'mps'

    #17 is (8*colors) + 1
    small_input_shape = (17, FLAGS.small_board_size, FLAGS.small_board_size)
    small_num_actions = FLAGS.small_board_size*FLAGS.small_board_size + 1

    large_env = GoEnv(komi=FLAGS.large_komi, num_stack=FLAGS.num_stack)
    large_input_shape = large_env.observation_space.shape
    large_num_actions = large_env.action_space.n

    def small_network_builder():
        return AlphaZeroNet(
            small_input_shape,
            small_num_actions,
            FLAGS.num_res_blocks,
            FLAGS.num_filters,
            FLAGS.num_fc_units,
        )

    def large_network_builder():
        return AlphaZeroNet(
            large_input_shape,
            large_num_actions,
            FLAGS.num_res_blocks,
            FLAGS.num_filters,
            FLAGS.num_fc_units,
        )

    def large_network_builder_expand():
        return AlphaZeroNet(
            large_input_shape,
            large_num_actions,
            FLAGS.num_res_blocks+2,
            FLAGS.num_filters,
            FLAGS.num_fc_units,
        )

    def load_checkpoint_for_net(network, ckpt_file, device):
        if ckpt_file and os.path.isfile(ckpt_file):
            loaded_state = torch.load(ckpt_file, map_location=torch.device(device))
            network.load_state_dict(loaded_state['network'])
        else:
            logger.warning(f'Invalid checkpoint file "{ckpt_file}"')

    def copy_all_layers(small_net, large_net):
        #copy weights of conv layer
        large_net.conv_block.load_state_dict(small_net.conv_block.state_dict())
        #copy weights of resnet layers
        large_net.res_blocks.load_state_dict(small_net.res_blocks.state_dict())
        #copy weights of policy head, where parameters are equal size
        for i in range(4):
            large_net.policy_head[i].load_state_dict(small_net.policy_head[i].state_dict())
        #copy weights of value head, where parameters are equal size
        for i in range(4):
            large_net.value_head[i].load_state_dict(small_net.value_head[i].state_dict())

    def copy_all_layers_expand(small_net, large_net):
        #copy weights of conv layer
        large_net.conv_block.load_state_dict(small_net.conv_block.state_dict())
        #copy weights of resnet layers
        for i in range(FLAGS.num_res_blocks):
            large_net.res_blocks[i].load_state_dict(small_net.res_blocks[i].state_dict())
        
        #copy weights of policy head, where parameters are equal size
        for i in range(4):
            large_net.policy_head[i].load_state_dict(small_net.policy_head[i].state_dict())
        #copy weights of value head, where parameters are equal size
        for i in range(4):
            large_net.value_head[i].load_state_dict(small_net.value_head[i].state_dict())


    #load small network
    small_network = small_network_builder().to(runtime_device)
    disable_auto_grad(small_network)
    load_checkpoint_for_net(small_network, FLAGS.ckpt, runtime_device)

    # keep the same amount of blocks and simply copy the weigths where possible    
    large_network = large_network_builder().to(runtime_device)
    disable_auto_grad(large_network)
    copy_all_layers(small_network, large_network)

    # add 2 res_net blocks
    # large_network_expand = large_network_builder_expand().to(runtime_device)
    # disable_auto_grad(large_network_expand)
    # copy_all_layers_expand(small_network, large_network_expand)

    
    # Create checkpoint
    ckpt_file = os.path.abspath('./snellius_copied_networks/9x9_9blocks_64width_copied_from_5x5_9blocks_45min.ckpt')
    torch.save(
        {
            'network': large_network.state_dict(),
            'optimizer': None,
            'lr_scheduler': None,
            'training_steps': None,
        },
        ckpt_file,
    )
    
    # Create checkpoint
    # ckpt_file = os.path.abspath('./snellius_expanded_networks/9x9_9blocks_64width_expanded_from_7x7_7blocks.ckpt')
    # torch.save(
    #     {
    #         'network': large_network_expand.state_dict(),
    #         'optimizer': None,
    #         'lr_scheduler': None,
    #         'training_steps': None,
    #     },
    #     ckpt_file,
    # )

    pass



if __name__ == '__main__':
    main()