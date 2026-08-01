import random
import time

import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable

grid_shape = (25, 40)
dim_pattern = grid_shape[0] * grid_shape[1]
dim_neuron = dim_pattern
num_patterns = 100
NBPRESCYCLES = 2
PRESTIME = 6
PRESTIMETEST = 6
INTERPRESDELAY = 4
NBSTEPS = NBPRESCYCLES * ((PRESTIME + INTERPRESDELAY) * num_patterns) + PRESTIMETEST

num_episodes = 1000
scale = 20.0
ssm_update_rate = 0.01
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def generate_inputs_and_target(device):
    input_t = np.zeros((NBSTEPS, 1, dim_neuron))
    patterns = []
    for _ in range(num_patterns):
        patterns.append(2 * np.random.randint(2, size=dim_pattern) - 1)

    testpattern = random.choice(patterns).copy()
    degradedtestpattern = testpattern * np.random.randint(2, size=dim_pattern)

    for nc in range(NBPRESCYCLES):
        np.random.shuffle(patterns)
        for ii in range(num_patterns):
            for nn in range(PRESTIME):
                numi = nc * (num_patterns * (PRESTIME + INTERPRESDELAY)) + ii * (PRESTIME + INTERPRESDELAY) + nn
                input_t[numi][0][:] = patterns[ii][:]

    for nn in range(PRESTIMETEST):
        input_t[-PRESTIMETEST + nn][0][:] = degradedtestpattern[:]

    input_t = scale * torch.from_numpy(input_t.astype(np.float32)).to(device)
    target = torch.from_numpy(testpattern.astype(np.float32)).to(device)
    return input_t, target


def as_grid(x):
    return x.reshape(grid_shape)


def output_bits(values):
    threshold = 0.5 if values.min() >= 0.0 else 0.0
    return values >= threshold


class RealtimeView:
    def __init__(self):
        plt.ion()
        self.fig = plt.figure(figsize=(13, 7), constrained_layout=True)
        gs = self.fig.add_gridspec(2, 4, height_ratios=[4, 1.6])
        axes = [self.fig.add_subplot(gs[0, i]) for i in range(4)]
        self.curve_ax = self.fig.add_subplot(gs[1, :])

        panels = [
            ("Target pattern", "bwr", -1, 1),
            ("Degraded test input", "bwr", -1, 1),
            ("Network output", "bwr", -1, 1),
            ("Wrong bits", "gray_r", 0, 1),
        ]
        blank = np.zeros(grid_shape)
        self.images = []
        for ax, (title, cmap, vmin, vmax) in zip(axes, panels):
            image = ax.imshow(blank, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            self.images.append(image)

        (self.line,) = self.curve_ax.plot([], [], color="#d62728", linewidth=2)
        self.marker = self.curve_ax.scatter([], [], color="#111111", s=24, zorder=3)
        self.curve_ax.set_xlim(0, max(1, num_episodes))
        self.curve_ax.set_ylim(0, 0.3)
        self.curve_ax.set_xlabel(f"sample index (every 1 episodes)")
        self.curve_ax.set_ylabel("mean error")
        self.curve_ax.grid(True, alpha=0.25)
        self.title = self.fig.suptitle("")
        self.errors = []
        plt.show(block=False)
        plt.pause(0.001)

    def is_open(self):
        return plt.fignum_exists(self.fig.number)

    def update(self, episode, target, degraded, output, wrong, mean_error):
        self.images[0].set_data(as_grid(target))
        self.images[1].set_data(as_grid(degraded))
        self.images[2].set_data(as_grid(output))
        self.images[3].set_data(as_grid(wrong))

        self.errors.append(mean_error)
        xs = np.arange(len(self.errors))
        ys = np.array(self.errors)
        self.line.set_data(xs, ys)
        self.marker.set_offsets(np.array([[xs[-1], ys[-1]]]))
        self.curve_ax.set_ylim(0, max(0.3, float(ys.max()) * 1.1))
        self.title.set_text(f"Differentiable plasticity: episode {episode} | mean error {mean_error:.4f}")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def hold(self):
        plt.ioff()
        plt.show()


def run_training(view):
    bias = Variable(0.01 * torch.randn(dim_neuron, dim_neuron, device=device), requires_grad=True)
    alpha = Variable(0.01 * torch.randn(dim_neuron, dim_neuron, device=device), requires_grad=True)
    optimizer = torch.optim.Adam([bias, alpha], lr=3e-4)

    window = []
    nowtime = time.time()
    print(f"device: {device}")
    print("Starting episodes...")

    for numiter in range(num_episodes):
        if not view.is_open():
            break

        y = Variable(torch.zeros(1, dim_neuron, device=device))
        ssm = Variable(torch.zeros(dim_neuron, dim_neuron, device=device))
        prompt, target = generate_inputs_and_target(device)
        optimizer.zero_grad()

        for token in prompt:
            tmp = bias + torch.mul(alpha, ssm)
            tmp = torch.matmul(y, tmp) + Variable(token, requires_grad=False)
            yout = torch.tanh(tmp)
            y = yout
            tmp = torch.ger(y[0], yout[0])
            ssm = (1.0 - ssm_update_rate) * ssm + ssm_update_rate * tmp

        loss = (y[0] - Variable(target, requires_grad=False)).pow(2).sum()
        loss.backward()
        optimizer.step()

        to = target.detach().cpu().numpy()
        yo = y.detach().cpu().numpy()[0]
        degraded = token[0].detach().cpu().numpy() / scale
        wrong = output_bits(yo) != (to > 0)
        lossnum = np.mean(wrong)
        window.append(lossnum)

        if True:
            mean_error = float(np.mean(window))
            if device.type == "cuda":
                torch.cuda.synchronize()
            view.update(numiter, to, degraded, yo, wrong.astype(np.float32), mean_error)
            window.clear()


def main():
    if grid_shape[0] * grid_shape[1] != dim_pattern:
        raise ValueError("grid_shape must multiply to 1000")
    view = RealtimeView()
    run_training(view)
    if view.is_open():
        view.hold()


if __name__ == "__main__":
    main()
