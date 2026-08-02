import torch
import torch.nn.functional as F
import random
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using:", device)

# State channels are hidden NCA computational channels
# with the exception of the first 4 channels being the output channel.
# channel 0 - (R)ed Channel 1 - (G)reen Channel 2 - (B)lue Channel 3 - (A)lpha
state_channels = 128
class_dim = 32  # Channels for each class embedding vector
variant_dim = 32  # channels for each varient embedding vector
total_channels = state_channels + class_dim + variant_dim

# internal 256 channel expansion gives the ability to create a information bottleneck
# NCA has space to spread out information in high dimentions.
# but by conv 3 has to compress useful information in half the channels.
conv1 = nn.Conv2d(192, 256, kernel_size=3, padding=1).to(device)
conv2 = nn.Conv2d(256, 256, kernel_size=1).to(device)
conv3 = nn.Conv2d(256, 128, kernel_size=1).to(device)

nn.init.zeros_(conv3.weight)
nn.init.zeros_(conv3.bias)

# create the embedding, 5 classes and 5 varients.
# 25 unique combinations of 1 class and 1 varient
class_embed = nn.Embedding(5, 32).to(device)
variant_embed = nn.Embedding(5, 32).to(device)

# create optimizer, starting lr is low because over long rollouts explosion has high chances
optimizer = torch.optim.AdamW(
    list(conv1.parameters()) + list(conv2.parameters()) +
    list(conv3.parameters()) + list(class_embed.parameters()) +
    list(variant_embed.parameters()),
    lr=0.0001, weight_decay=0.01
)

# load emoji tensors, and store them in the array, making it easier to load the targets for loss checking
targets_nested = torch.load('/kaggle/input/datasets/janmejaykhandelwal/target/emoji_targets.pt', map_location=device)
targets = [[emoji.to(device) for emoji in emoji_type] for emoji_type in targets_nested]


# 1 step funtion, uses nested convs to give a 7x7 convolution while strictly maintaiiining the 3x3 locality limit of NCA
# relu is activation function to prevent saturation that is caused by sigmoid and tanh
# conv 3 doesn't have any activation function as that allows negative values to leak into the grid, allowing to correct
def step(grid):
    update1 = torch.relu(conv1(grid))
    update2 = torch.relu(conv2(update1))
    update3 = conv3(update2)
    alpha = grid[:, 3:4, :, :]
    alive_mask = F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > 0.1

    update3 = update3 * alive_mask

    grid_updated = grid[:, 0:128] + update3 * 0.1

    grid_static = grid[:, 128:192]

    new_grid = torch.cat([grid_updated, grid_static], dim=1)
    return new_grid


# loss function - using L1 loss instead of MSE as L1 is more forgiving
# this lets NCA take risks, and try to match the smooth gradients emoji have
def lossFunc(grid, target):
    result = grid[0, 0:4, :, :]
    loss = nn.L1Loss()(result, target)
    return loss


def trainingLoop(class_index, variant_index, iteration):
    grid = torch.zeros(1, 192, 40, 40, device=device)
    # grid setup and seed creation. inject the seed into the last 64 channels
    seed = torch.cat([
        class_embed(torch.tensor(class_index, device=device)),
        variant_embed(torch.tensor(variant_index, device=device))
    ])

    # --- BROADCAST AND SPARK FIX ---
    grid[0, 128:192, :, :] = seed.view(64, 1, 1)
    grid[0, 3, 20, 20] = 1.0
    # -------------------------------

    optimizer.zero_grad()

    # randomize steps, a method introduced Growing neural Cellular automata, allows stability, and removed step informed timers within hidden channels of NCA
    steps = random.randint(140, 180)
    for _ in range(steps):
        grid = step(grid)

    loss = lossFunc(grid, targets[class_index][variant_index])

    # logging to see is loss starts going down
    if iteration % 1000 == 0:
        print(f"Iter {iteration} | C{class_index}V{variant_index} | loss: {loss.item():.6f}")
        save_weights(iteration)

    # backward pass
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(conv1.parameters()) + list(conv2.parameters()) + list(conv3.parameters()),
        1.0
    )
    optimizer.step()


def save_weights(iteration):
    torch.save({
        'iteration': iteration,
        'conv1': conv1.state_dict(),
        'conv2': conv2.state_dict(),
        'conv3': conv3.state_dict(),
        'class_embed': class_embed.state_dict(),
        'variant_embed': variant_embed.state_dict(),
        'optimizer': optimizer.state_dict()
    }, '10_params_25_imgs.pth')


if __name__ == "__main__":
    for i in range(200000):
        _class = random.randint(0, 4)
        _varient = random.randint(0, 4)
        trainingLoop(_class, _varient, i)
