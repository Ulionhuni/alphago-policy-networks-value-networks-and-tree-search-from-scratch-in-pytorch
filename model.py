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

# Step 6 - RolloutPolicy
import math


class RolloutPolicy:
    """Linear softmax over binary pattern features (save atari, neighbour of the last move, 3x3 pattern)."""

    OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    def __init__(self):
        self.index = {}  # feature key -> weight index
        self.w = []      # float weights

    def features(self, game, p):
        n = game.n
        me = game.to_play
        r, c = divmod(p, n)
        keys = []

        # save_atari: an own neighbouring chain in atari, and the move leaves >= 2 liberties
        in_atari = False
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n:
                q = rr * n + cc
                if game.board[q] == me and len(game.chain(q)[1]) == 1:
                    in_atari = True
                    break
        if in_atari:
            libs = game.move_info(p)[3]
            if (libs if isinstance(libs, int) else len(libs)) >= 2:
                keys.append(("save_atari",))

        # neighbour: within the 8-neighbourhood of the previous board move
        last = game.last_move
        if last is not None and last != game.pass_move:
            lr_, lc = divmod(last, n)
            dr, dc = r - lr_, c - lc
            if max(abs(dr), abs(dc)) == 1:
                keys.append(("neighbour", dr, dc))

        # pattern: 3x3 neighbourhood codes
        codes = []
        for dr, dc in self.OFFSETS:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < n and 0 <= cc < n):
                codes.append(0)
                continue
            q = rr * n + cc
            s = game.board[q]
            if s == 0:
                codes.append(1)
            else:
                L = min(len(game.chain(q)[1]), 3)
                codes.append(1 + L if s == me else 4 + L)
        keys.append(("pattern", *codes))
        return keys

    def _score(self, keys):
        return sum(self.w[self.index[k]] for k in keys if k in self.index)

    @staticmethod
    def _softmax(scores):
        if not scores:
            return []
        m = max(scores)
        e = [math.exp(s - m) for s in scores]
        t = sum(e)
        return [v / t for v in e]

    def probs(self, game, moves):
        return self._softmax([self._score(self.features(game, p)) for p in moves])

    def train_step(self, game, move, moves, lr):
        feats = [self.features(game, p) for p in moves]
        for keys in feats:
            for k in keys:
                if k not in self.index:
                    self.index[k] = len(self.w)
                    self.w.append(0.0)
        pr = self._softmax([self._score(keys) for keys in feats])
        for p, keys, q in zip(moves, feats, pr):
            g = lr * ((1.0 if p == move else 0.0) - q)
            for k in keys:
                self.w[self.index[k]] += g

    def act(self, game, rng):
        moves = game.sensible_moves()
        if not moves:
            return game.pass_move
        u = rng.random()
        total = 0.0
        for p, q in zip(moves, self.probs(game, moves)):
            total += q
            if total > u:
                return p
        return moves[-1]

# Step 7 - sample_moves
import torch


def sample_moves(net, games, generator):
    """One batched forward pass; sample a sensible move per game (pass if none). Returns (moves list, x, mask)."""
    x = torch.stack([feature_planes(g) for g in games])
    mask = x[:, 44].flatten(1).bool()

    moves = [g.pass_move for g in games]
    rows = [i for i in range(len(games)) if bool(mask[i].any())]
    has = mask.any(dim=1)  # (B,) bool: games with at least one sensible move
    if has.any():
        with torch.no_grad():
            probs = net(x[has], mask[has]).exp()
        picks = torch.multinomial(probs, 1, generator=generator).squeeze(1).tolist()
        rows = [i for i, h in enumerate(has.tolist()) if h]
        for i, m in zip(rows, picks):
            moves[i] = m
    return moves, x, mask

# Step 8 - self_play
import torch

def _game_over(game):
    """True once the game has ended (supports is_over() / over / game_over)."""
    for name in ("is_over", "over", "game_over", "done"):
        if hasattr(game, name):
            a = getattr(game, name)
            return bool(a() if callable(a) else a)
    raise AttributeError("GoGame has no is_over/over/game_over/done")
    
def self_play(current, opponent, n_games, generator, n=5, komi=0.5):
    """current is black in even games, white in odd ones. Returns (x, mask, actions, z, wins) for current's moves."""
    games = [GoGame(n, komi) for _ in range(n_games)]
    colour = [1 if i % 2 == 0 else 2 for i in range(n_games)] # current's colour in game i
    rec_x = [[] for _ in range(n_games)]
    rec_m = [[] for _ in range(n_games)]
    rec_a = [[] for _ in range(n_games)]

    while True: 
        live = [i for i in range(n_games) if not _game_over(games[i])]
        if not live: 
            break
        mine = [i for i in live if games[i].to_play == colour[i]]
        theirs = [i for i in live if games[i].to_play != colour[i]]

        chosen = {}
        if mine: 
            moves, x, mask = sample_moves(current, [games[i] for i in mine], generator)
            for k, i in enumerate(mine):
                chosen[i] = moves[k]
                if moves[k] != games[i].pass_move:
                    rec_x[i].append(x[k])
                    rec_m[i].append(mask[k])
                    rec_a[i].append(moves[k])
        if theirs: 
            moves, _, _ = sample_moves(opponent, [games[i] for i in theirs], generator)
            for k, i in enumerate(theirs):
                chosen[i] = moves[k]
        
        for i, m in chosen.items():
            games[i].play(m)
        
    won = [games[i].winner() == colour[i] for i in range(n_games)]
    wins = sum(won)

    xs = [p for i in range(n_games) for p in rec_x[i]]
    ms = [p for i in range(n_games) for p in rec_m[i]]
    acts = [p for i in range(n_games) for p in rec_a[i]]
    z = [1.0 if won[i] else -1.0 for i in range(n_games) for _ in rec_a[i]]

    M = len(acts)
    N = n * n
    return (
        torch.stack(xs) if M else torch.zeros(0, 46, n, n),
        torch.stack(ms) if M else torch.zeros(0, 46, dtype=torch.bool),
        torch.tensor(acts, dtype=torch.int64),
        torch.tensor(z, dtype=torch.float32),
        int(wins)
    )

# Step 9 - train_rl_policy
import copy
import torch


def train_rl_policy(sl_net, iterations, n_games, pool_every, lr, generator):
    """REINFORCE self-play from a copy of sl_net against opponents drawn from a pool. Returns (net, pool, history)."""
    net = copy.deepcopy(sl_net)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    opponent = copy.deepcopy(sl_net) # separate network; its weights are reloaded from the pool
    pool = [copy.deepcopy(sl_net.state_dict())]
    history = []

    for it in range(1, iterations + 1):
        k = int(torch.randint(len(pool), (1,), generator=generator))
        opponent.load_state_dict(pool[k])

        x, mask, actions, z, wins = self_play(net, opponent, n_games, generator)

        logp = net(x, mask).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = -(z * logp).sum() / n_games
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        history.append(wins / n_games)
        if it % pool_every == 0:
            pool.append(copy.deepcopy(net.state_dict()))
    return net, pool, history

# Step 10 - value_positions
import torch


def value_positions(sl_net, rl_net, n_games, u_max, generator, all_positions=False, n=5, komi=0.5):
    """SL moves before U, a uniform random move at U, RL moves after; keep (s_{U+1}, z) per game, or every position."""
    games = [GoGame(n, komi) for _ in range(n_games)]
    U = torch.randint(1, u_max + 1, (n_games,), generator=generator).tolist()
    kept = [[] for _ in range(n_games)] # per game: list of (planes, player to move)

    while True:
        live = [i for i in range(n_games) if not _game_over(games[i])]
        if not live: 
            break
        
        if all_positions: 
            for i in live:
                kept[i].append((feature_planes(games[i], value=True), games[i].to_play))
        
        sl_group = [i for i in live if games[i].moves + 1 < U[i]]
        rl_group = [i for i in live if games[i].moves + 1 > U[i]]
        rand_group = [i for i in live if games[i].moves + 1 == U[i]]

        chosen = {}
        if sl_group: 
            moves, _, _ = sample_moves(sl_net, [games[i] for i in sl_group], generator)
            chosen.update(zip(sl_group, moves))
        if rl_group:
            moves, _, _ = sample_moves(rl_net, [games[i] for i in rl_group], generator)
            chosen.update(zip(rl_group, moves))
        for i in rand_group:
            legal = list(games[i].legal_moves())
            if legal:
                chosen[i] = legal[int(torch.randint(len(legal), (1,), generator=generator))]
            else:
                chosen[i] = games[i].pass_move
        
        for i, m in chosen.items():
            games[i].play(m)
        
        if not all_positions:
            for i in rand_group:
                g = games[i]
                if not _game_over(g):
                    kept[i].append((feature_planes(g, value=True), g.to_play))
    
    xs, z = [], []
    for i in range(n_games):
        w = games[i].winner()
        for planes, player in kept[i]:
            xs.append(planes)
            z.append(1.0 if player == w else -1.0)
    
    return (
        torch.stack(xs) if xs else torch.zeros(0, 47, n, n),
        torch.tensor(z, dtype=torch.float32)
    )

# Step 11 - ValueNet
import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueNet(nn.Module):
    """5x5 conv, (layers - 1) 3x3 convs, 1x1 conv, fully connected hidden layer, tanh output of shape (B,)."""

    def __init__(self, planes=47, k=32, layers=5, n=5, hidden=256):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(planes, k, 5, padding=2)]
            + [nn.Conv2d(k, k, 3, padding=1) for _ in range(layers - 1)]
        )
        self.head = nn.Conv2d(k, 1, 1)
        self.fc = nn.Linear(n * n, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        for conv in self.convs:
            x = torch.relu(conv(x))
        x = self.head(x).flatten(1)
        x = torch.relu(self.fc(x))
        return torch.tanh(self.out(x)).squeeze(1)

# Step 12 - Node
import math


class Node:
    """A search-tree position: edges with prior P, counts Nv / Nr, total values Wv / Wr and a child node."""

    def __init__(self, game, priors):
        self.game = game
        self.edges = {
            a: {"P": float(p), "Nv": 0, "Nr": 0, "Wv": 0.0, "Wr": 0.0, "child": None}
            for a, p in priors.items()
        }

    def q(self, a, lam):
        """(1 - lam) * Wv / Nv + lam * Wr / Nr, a term with count 0 counting as 0."""
        e = self.edges[a]
        qv = e["Wv"] / e["Nv"] if e["Nv"] else 0.0
        qr = e["Wr"] / e["Nr"] if e["Nr"] else 0.0
        return (1 - lam) * qv + lam * qr

    def select(self, c_puct, lam):
        """argmax over edges of q + c_puct * P * sqrt(sum of Nr) / (1 + Nr); first edge on ties."""
        sqrt_total = math.sqrt(sum(e["Nr"] for e in self.edges.values()))
        best, best_score = None, -math.inf
        for a, e in self.edges.items():
            score = self.q(a, lam) + c_puct * e["P"] * sqrt_total / (1 + e["Nr"])
            if score > best_score:  # strict: ties keep the first move in edge order
                best, best_score = a, score
        return best

# Step 13 - backup
def add_virtual_loss(path, n_vl):
    """On every (node, a) of the path: Nr += n_vl, Wr -= n_vl."""
    for node, a in path:
        e = node.edges[a]
        e["Nr"] += n_vl
        e["Wr"] -= n_vl


def backup(path, leaf_player, v, z, n_vl):
    """Replace the virtual loss by the rollout result z and add the value v (if not None), signed per node."""
    for node, a in path:
        e = node.edges[a]
        sign = 1.0 if node.game.to_play == leaf_player else -1.0
        e["Nr"] += 1 - n_vl
        e["Wr"] += n_vl + sign * z
        if v is not None:
            e["Nv"] += 1
            e["Wv"] += sign * v

# Step 14 - mcts_move
import torch


def priors(sl_net, game, temperature):
    """SL prior over sensible moves: softmax(log p_sigma / temperature) over the sensible moves, as {move: probability}; {pass: 1.0} if none."""
    x = feature_planes(game)
    mask = x[44].flatten().bool()
    moves = [p for p, ok in enumerate(mask.tolist()) if ok]
    if not moves:
        return {game.pass_move: 1.0}
    with torch.no_grad():
        logp = sl_net(x.unsqueeze(0), mask.unsqueeze(0))[0]
    probs = torch.softmax(logp[moves] / temperature, dim=0).tolist()
    return dict(zip(moves, probs))

def _rollout_result(leaf, player, rollout, rng):
    """Play a copy of leaf to the end with the rollout policy; +1 if player wins, else -1."""
    g = leaf.copy()
    while not _game_over(g):
        g.play(rollout.act(g, rng))
    return 1.0 if g.winner() == player else -1.0

def mcts_move(game, sl_net, value_net, rollout, n_sim, lam, rng, c_puct=1.0, n_vl=3, n_thr=1, temperature=0.67):
    """n_sim simulations of selection, evaluation (value net and rollout mixed by lam), backup and expansion.
    Returns (most visited root move, root)."""
    root = Node(game.copy(), priors(sl_net, game, temperature))

    for _ in range(n_sim):
        # Selection
        path = []
        node = root
        while True:
            a = node.select(c_puct, lam)
            path.append((node, a))
            child = node.edges[a]["child"]
            if child is None:
                break
            node = child

        # Virtual loss, then the leaf
        add_virtual_loss(path, n_vl)
        leaf = node.game.copy()
        leaf.play(a)
        player = leaf.to_play

        # Evaluation
        over = _game_over(leaf)
        if over:
            v = z = 1.0 if leaf.winner() == player else -1.0
        else:
            if lam < 1:
                with torch.no_grad():
                    v = float(value_net(feature_planes(leaf, value=True).unsqueeze(0)))
            else:
                v = None
            z = _rollout_result(leaf, player, rollout, rng) if lam > 0 else 0.0

        # Backup
        backup(path, player, v, z, n_vl)

        # Expansion
        edge = node.edges[a]
        if edge["child"] is None and edge["Nr"] > n_thr and not over:
            edge["child"] = Node(leaf, priors(sl_net, leaf, temperature))

    best, best_n = None, -1
    for a, e in root.edges.items():
        if e["Nr"] > best_n:
            best, best_n = a, e["Nr"]
    return best, root

