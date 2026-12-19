"""
AlphaGo: Policy Networks, Value Networks and Tree Search from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - feature_planes
import torch


def feature_planes(game, value=False):
    """46 binary planes (47 with value=True) of shape (C, n, n), relative to the player to move."""
    n = game.n
    N = n * n
    me = game.to_play
    opp = 3 - me

    def count(x):
        return x if isinstance(x, int) else len(x)

    F = torch.zeros(47 if value else 46, N, dtype=torch.float32)

    # Plane 3: ones everywhere; plane 45 stays zeros
    F[3] = 1.0

    lib_cache = {} # stone -> liberties of its chain (one chain() call per chain)
    for p in range(N):
        c = game.board[p]

        if c != 0:
            # Planes 0-1: stone colour relative to the mover
            F[0 if c == me else 1, p] = 1.0

            # Planes 4-11: turns since the stone was placed
            t = game.moves - game.played_at[p] + 1
            if t >= 1: 
                F[4 + min(t, 8) - 1,p] = 1.0
            
            # Planes 12-19: liberties of the stone's chain
            if p not in lib_cache:
                stones, libs = game.chain(p)
                L = count(libs)
                for s in stones:
                    lib_cache[s] = L
            L = lib_cache[p]
            if L >= 1:
                F[12 + min(L, 8) - 1, p] = 1.0
            continue

        # Plane 2: empty point
        F[2, p] = 1.0

        # Planes 20-44: only for legal moves
        legal, captured, size, libs = game.move_info(p)
        if not legal:
            continue

        C = count(captured)
        if C > 0:
            F[20 + min(C, 8) - 1, p] = 1.0

        L = count(libs)
        if L == 1:
            F[28 + min(count(size), 8) - 1, p] = 1.0
        if L >= 1:
            F[36 + min(L, 8) - 1, p] = 1.0

        if not game.is_eye(p):
            F[44, p] = 1.0

    # Plane 46: black to move
    if value and me == 1:
        F[46] = 1.0

    return F.view(-1, n, n)

# Step 2 - symmetries
import torch


def symmetries(planes, move):
    """(C, n, n) planes and a point -> ((8, C, n, n) transformed planes, (8,) transformed points); index 0 unchanged."""
    n = planes.shape[-1]
    onehot = torch.zeros(n, n)
    onehot.view(-1)[move] = 1.0

    xs, moves = [], []
    for j in range(8):
        x = torch.rot90(planes, j % 4, dims=(-2, -1))
        m = torch.rot90(onehot, j % 4, dims=(-2, -1))
        if j >= 4:
            x = torch.flip(x, dims=(-1,))
            m = torch.flip(m, dims=(-1,))
        xs.append(x)
        moves.append(int(m.reshape(-1).argmax()))

    return torch.stack(xs), torch.tensor(moves, dtype=torch.int64)

# Step 3 - expert_positions
import torch


def expert_positions(records, n=5, komi=0.5):
    """Replay move lists; one example per non-pass move: (planes, legal mask, move, outcome for the mover, game index)."""
    N = n * n
    xs, legals, moves, colours, ids, z = [], [], [], [], [], []

    for g, record in enumerate(records):
        game = GoGame(n, komi)
        start = len(moves)

        for m in record:
            if m != N:
                xs.append(feature_planes(game))
                legals.append([game.board[p] == 0 and bool(game.is_legal(p)) for p in range(N)])
                moves.append(m)
                colours.append(game.to_play)
                ids.append(g)
            game.play(m)

        w = game.winner()
        z.extend(1.0 if c == w else -1.0 for c in colours[start:])

    M = len(moves)
    x = torch.stack(xs) if M else torch.zeros(0, 46, n, n)
    return (
        x,
        torch.tensor(legals, dtype=torch.bool).reshape(M, N),
        torch.tensor(moves, dtype=torch.int64),
        torch.tensor(z, dtype=torch.float32),
        torch.tensor(ids, dtype=torch.int64),
    )

# Step 4 - PolicyNet
import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNet(nn.Module):
    """5x5 conv, (layers - 2) 3x3 convs, 1x1 conv + a bias per point; log-softmax over the legal points."""

    def __init__(self, planes=46, k=32, layers=5, n=5):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(planes, k, 5, padding=2)]
            + [nn.Conv2d(k, k, 3, padding=1) for _ in range(layers - 2)]
        )
        self.head = nn.Conv2d(k, 1, 1, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(n * n))

    def forward(self, x, legal):
        for conv in self.convs:
            x = torch.relu(conv(x))
        logits = self.head(x).flatten(1) + self.position_bias
        logits = logits.masked_fill(~legal, float("-inf"))
        return torch.log_softmax(logits, dim=1)

# Step 5 - sl_step
import torch


def sl_step(net, optimizer, x, legal, moves):
    """One SGD step on -mean log p(expert move | position); returns the loss before the step as a float."""
    logp = net(x, legal)
    loss = -logp.gather(1, moves.unsqueeze(1)).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

