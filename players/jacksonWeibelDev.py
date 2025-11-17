# agent.py
import os
import time
import traceback
import numpy as np
from collections import deque
from threading import Lock
from flask import Flask, request, jsonify

# Game logic (provided in your repo)
from case_closed_game import Game, Direction, GameResult

# ---------------------------
# PyTorch (CPU-only inference)
# ---------------------------
import torch
import torch.nn as nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
DEVICE = "cpu"  # inference strictly on CPU

# ---------------------------
# Flask + Global State
# ---------------------------
app = Flask(__name__)
game_lock = Lock()

GLOBAL_GAME = Game()
LAST_POSTED_STATE = {}

PARTICIPANT = os.environ.get("PARTICIPANT", "YourTeam")
AGENT_NAME = os.environ.get("AGENT_NAME", "TronDQN")
AGENT_ID = os.environ.get("AGENT_ID", "1")  # "1" or "2"

# ---------------------------
# Directions / helpers
# ---------------------------
DIRS = [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]
OPP = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}

def wrap(x, y, W, H):
    return (x % W, y % H)

def step_cell(pos, d, W, H):
    dx, dy = d.value
    return wrap(pos[0] + dx, pos[1] + dy, W, H)

def infer_heading(trail):
    if len(trail) < 2:
        return Direction.RIGHT
    (x1, y1), (x2, y2) = trail[-2], trail[-1]
    dx, dy = x2 - x1, y2 - y1
    # handle torus wrap (width=20, height=18 default)
    if dx > 1:  dx = -1
    if dx < -1: dx =  1
    if dy > 1:  dy = -1
    if dy < -1: dy =  1
    for d in DIRS:
        if (dx, dy) == d.value:
            return d
    return Direction.RIGHT

def read_pov(player_number, state):
    """
    Returns a bunch of POV info for the current player:
    W,H, board, my_trail, opp_trail, my_boosts, head, cur_dir, occupied, is_free(callable)
    """
    board = state.get("board", [])
    H = len(board) or GLOBAL_GAME.board.height
    W = len(board[0]) if board else GLOBAL_GAME.board.width

    if player_number == 1:
        my_trail  = [tuple(p) for p in state.get("agent1_trail", [])]
        opp_trail = [tuple(p) for p in state.get("agent2_trail", [])]
        my_boosts = int(state.get("agent1_boosts", 0))
    else:
        my_trail  = [tuple(p) for p in state.get("agent2_trail", [])]
        opp_trail = [tuple(p) for p in state.get("agent1_trail", [])]
        my_boosts = int(state.get("agent2_boosts", 0))

    head = my_trail[-1] if my_trail else (0, 0)
    cur_dir = infer_heading(my_trail)

    occupied = set(my_trail) | set(opp_trail)

    def is_free(cell):
        if board:
            x, y = cell
            return 0 <= x < W and 0 <= y < H and board[y][x] == 0
        return cell not in occupied

    return W, H, board, my_trail, opp_trail, my_boosts, head, cur_dir, occupied, is_free

def corridor_len(head, d, is_free, W, H, limit=3):
    pos = head
    cnt = 0
    for _ in range(limit):
        pos = step_cell(pos, d, W, H)
        if not is_free(pos): break
        cnt += 1
    return cnt

def torus_dist(a, b, W, H):
    ax, ay = a; bx, by = b
    dx = min(abs(ax - bx), W - abs(ax - bx))
    dy = min(abs(ay - by), H - abs(ay - by))
    return dx + dy

def bfs_area(start, blocked, W, H, limit=None):
    """Flood-fill reachable area on torus; blocked is a set of occupied cells."""
    if start in blocked:
        return 0
    q = deque([start])
    seen = {start}
    c = 0
    while q:
        u = q.popleft()
        c += 1
        if limit is not None and c > limit:
            return c
        for d in DIRS:
            v = step_cell(u, d, W, H)
            if v not in seen and v not in blocked:
                seen.add(v)
                q.append(v)
    return c

def voronoi_score(my_head, opp_head, blocked, W, H, cap=None):
    """Approximate split of free cells by multi-source BFS distances."""
    from collections import deque as _dq
    q = _dq()
    dist_me, dist_opp = {}, {}

    if my_head not in blocked:
        q.append(('me', my_head)); dist_me[my_head] = 0
    if opp_head not in blocked:
        q.append(('opp', opp_head)); dist_opp[opp_head] = 0

    visited = set()
    while q:
        tag, u = q.popleft()
        if (tag, u) in visited: continue
        visited.add((tag, u))
        for d in DIRS:
            v = step_cell(u, d, W, H)
            if v in blocked: continue
            if tag == 'me':
                nv = dist_me[u] + 1
                if v not in dist_me or nv < dist_me[v]:
                    dist_me[v] = nv
                    q.append(('me', v))
            else:
                nv = dist_opp[u] + 1
                if v not in dist_opp or nv < dist_opp[v]:
                    dist_opp[v] = nv
                    q.append(('opp', v))

    me_cells = opp_cells = neutral = 0
    all_pos = set(dist_me) | set(dist_opp)
    for cell in all_pos:
        dm = dist_me.get(cell, 10**9)
        do = dist_opp.get(cell, 10**9)
        if dm < do: me_cells += 1
        elif do < dm: opp_cells += 1
        else: neutral += 1
        if cap and (me_cells + opp_cells + neutral) >= cap:
            break
    return me_cells, opp_cells, neutral

# ---------------------------
# Bully fallback policy
# ---------------------------
def choose_bully_move(player_number, state):
    W, H, board, my_trail, opp_trail, my_boosts, head, cur_dir, occupied, is_free = read_pov(player_number, state)
    opp_head = opp_trail[-1] if opp_trail else head

    # candidate dirs (no reverse)
    cands = [d for d in DIRS if d != OPP[cur_dir]]
    # avoid instant death
    cands = [d for d in cands if is_free(step_cell(head, d, W, H))]

    if not cands:
        cands = [d for d in DIRS if d != OPP[cur_dir]]
        cands.sort(key=lambda d: corridor_len(head, d, is_free, W, H, limit=1), reverse=True)
        chosen = cands[0]
    else:
        best, best_val = None, -1e9
        for d in cands:
            n_my = step_cell(head, d, W, H)
            blocked_next = set(occupied); blocked_next.add(n_my)
            me_cells, opp_cells, neutral = voronoi_score(n_my, opp_head, blocked_next, W, H, cap=200)
            my_area = bfs_area(n_my, blocked_next, W, H, limit=200)
            score = (my_area - 1.6 * opp_cells) + 0.2 * neutral
            if d == cur_dir: score += 0.5
            score += 0.05 * corridor_len(head, d, is_free, W, H, limit=3)
            if score > best_val:
                best_val, best = score, d
        chosen = best

    move = {Direction.UP:"UP", Direction.DOWN:"DOWN",
            Direction.LEFT:"LEFT", Direction.RIGHT:"RIGHT"}[chosen]

    # conservative boost: only if near opp and two-step path safe
    if my_boosts > 0 and opp_trail:
        n1 = step_cell(head, chosen, W, H)
        n2 = step_cell(n1, chosen, W, H)
        def safe(p):
            if board:
                x,y = p
                return 0 <= x < W and 0 <= y < H and board[y][x] == 0
            return p not in occupied
        if torus_dist(head, opp_trail[-1], W, H) <= 3 and safe(n1) and safe(n2):
            if torus_dist(n2, opp_trail[-1], W, H) <= 1 or n2 == opp_trail[-1]:
                move = f"{move}:BOOST"
    return {"move": move}

# ---------------------------
# Model (same architecture used in training)
# ---------------------------
class TronNet(nn.Module):
    def __init__(self, in_ch=5, height=18, width=20, global_dim=7, n_actions=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        )
        conv_out = 64 * height * width
        self.fc_map = nn.Sequential(nn.Flatten(), nn.Linear(conv_out, 256), nn.ReLU())
        self.fc_global = nn.Sequential(nn.Linear(global_dim, 64), nn.ReLU())
        self.head = nn.Linear(256 + 64, n_actions)

    def forward(self, map_tensor, global_tensor):
        fm = self.conv(map_tensor)          # (B,64,H,W)
        fm = self.fc_map(fm)                # (B,256)
        fg = self.fc_global(global_tensor)  # (B,64)
        x = torch.cat([fm, fg], dim=-1)     # (B,320)
        return self.head(x)                 # (B,8)

# ---------------------------
# NN loading + featurization
# ---------------------------
MODEL = None

def load_model():
    global MODEL
    try:
        MODEL = TronNet().to(DEVICE)
        # Default path in player_utils, but allow override via environment variable
        default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'player_utils', 'jacksonWeibelDev', 'weights_cnn.pt')
        default_path = os.path.abspath(default_path)
        model_path = os.getenv("MODEL_WEIGHTS", default_path)
        state = torch.load(model_path, map_location=DEVICE)
        MODEL.load_state_dict(state)
        MODEL.eval()
        print(f"[agent] Loaded weights from {model_path} on CPU")
    except Exception as e:
        print("[agent] Could not load model weights:", e)
        MODEL = None

def featurize_for_nn(player_number, state):
    """
    Returns (obs_map[1,5,H,W], obs_global[1,7], legal_mask[8])
    """
    W, H, board, my_trail, opp_trail, my_boosts, head, cur_dir, occupied, is_free = read_pov(player_number, state)

    # 5 map channels: my_trail, opp_trail, my_head, opp_head, occupied
    board_np = np.array(board if board else [[0]*W for _ in range(H)], dtype=np.float32)
    ch_my  = np.zeros_like(board_np)
    ch_opp = np.zeros_like(board_np)
    ch_hm  = np.zeros_like(board_np)
    ch_ho  = np.zeros_like(board_np)

    if my_trail:
        arr = np.array(my_trail, dtype=int)
        ch_my[arr[:,1] % H, arr[:,0] % W] = 1.0
        head = my_trail[-1]
    ch_hm[head[1] % H, head[0] % W] = 1.0

    if opp_trail:
        arr = np.array(opp_trail, dtype=int)
        ch_opp[arr[:,1] % H, arr[:,0] % W] = 1.0
        opp_head = opp_trail[-1]
        ch_ho[opp_head[1] % H, opp_head[0] % W] = 1.0
    else:
        opp_head = head

    obs_map = np.stack([ch_my, ch_opp, ch_hm, ch_ho, board_np], axis=0)[None, ...]  # (1,5,H,W)

    # 7-d global: [my_boosts/3, opp_boosts/3 (unknown -> 0), turn_norm, dir_onehot(4)]
    turn = float(state.get("turn_count", 0)) / 200.0
    dir_onehot = np.array([1.0 if cur_dir==d else 0.0 for d in DIRS], dtype=np.float32)
    obs_global = np.concatenate([[my_boosts/3.0, 0.0, turn], dir_onehot], axis=0)[None, ...].astype(np.float32)

    # legal mask (8 actions)
    legal = np.zeros(8, dtype=np.float32)
    opp_dir = OPP[cur_dir]
    for i, d in enumerate(DIRS):
        if d == opp_dir:
            continue  # cannot reverse
        n1 = step_cell(head, d, W, H)
        safe1 = (board_np[n1[1], n1[0]] == 0)
        if safe1:
            legal[i] = 1.0
            if my_boosts > 0:
                n2 = step_cell(n1, d, W, H)
                if board_np[n2[1], n2[0]] == 0:
                    legal[4 + i] = 1.0
    return obs_map, obs_global, legal

def pick_with_model(player_number, state):
    if MODEL is None:
        return None
    obs_map, obs_global, mask = featurize_for_nn(player_number, state)
    mask_t = torch.tensor(mask, dtype=torch.float32, device=DEVICE)[None, ...]  # (1,8)
    with torch.no_grad():
        q = MODEL(
            torch.tensor(obs_map, dtype=torch.float32, device=DEVICE),
            torch.tensor(obs_global, dtype=torch.float32, device=DEVICE),
        )  # (1,8)
        q[mask_t < 0.5] = -1e9
        a = int(torch.argmax(q, dim=-1).item())

    d = DIRS[a % 4]
    move = {Direction.UP:"UP", Direction.DOWN:"DOWN", Direction.LEFT:"LEFT", Direction.RIGHT:"RIGHT"}[d]
    if a >= 4:
        move += ":BOOST"
    return {"move": move}

# ---------------------------
# State sync (used by judge)
# ---------------------------
def _update_local_game_from_post(data: dict):
    global GLOBAL_GAME
    LAST_POSTED_STATE.update(data)

    H = int(data.get("board_height", getattr(GLOBAL_GAME.board, "height", 18)))
    W = int(data.get("board_width", getattr(GLOBAL_GAME.board, "width", 20)))
    if (H, W) != (GLOBAL_GAME.board.height, GLOBAL_GAME.board.width):
        GLOBAL_GAME = Game()
        GLOBAL_GAME.board.height = H
        GLOBAL_GAME.board.width  = W

    if "board" in data and data["board"]:
        GLOBAL_GAME.board.grid = data["board"]

    if "agent1_trail" in data:
        GLOBAL_GAME.agent1.trail = deque(tuple(p) for p in data["agent1_trail"])
    if "agent2_trail" in data:
        GLOBAL_GAME.agent2.trail = deque(tuple(p) for p in data["agent2_trail"])

    if "agent1_boosts" in data:
        GLOBAL_GAME.agent1.boosts_remaining = int(data["agent1_boosts"])
    if "agent2_boosts" in data:
        GLOBAL_GAME.agent2.boosts_remaining = int(data["agent2_boosts"])

    if "agent1_alive" in data:
        GLOBAL_GAME.agent1.alive = bool(data["agent1_alive"])
    if "agent2_alive" in data:
        GLOBAL_GAME.agent2.alive = bool(data["agent2_alive"])

    if "turn_count" in data:
        GLOBAL_GAME.turns = int(data["turn_count"])

# ---------------------------
# HTTP Routes
# ---------------------------
@app.get("/")
def meta():
    return jsonify({"participant": PARTICIPANT, "agent_name": AGENT_NAME, "agent_id": AGENT_ID}), 200

@app.route("/send-state", methods=["GET", "POST"])
def receive_state():
    data = request.get_json(silent=True) or {}
    with game_lock:
        _update_local_game_from_post(data)
    return jsonify({"status": "received"}), 200

@app.route("/send-move", methods=["GET", "POST"])
def send_move():
    # Extract player and deltas (judge may call via GET with query params)
    if request.method == "GET":
        player_number = int(request.args.get("player_number", 1))
        deltas = {}
        if "turn_count" in request.args:
            deltas["turn_count"] = int(request.args.get("turn_count"))
    else:
        payload = request.get_json(silent=True) or {}
        player_number = int(payload.get("player_number", 1))
        deltas = {k: v for k, v in payload.items()
                  if k not in ("player_number", "attempt_number")}

    start = time.time()
    with game_lock:
        state = dict(LAST_POSTED_STATE)
        state.update(deltas)

        # Try NN first
        try:
            res = pick_with_model(player_number, state)
            if res is None:
                res = choose_bully_move(player_number, state)
        except Exception:
            traceback.print_exc()
            res = choose_bully_move(player_number, state)

    # Last-resort guard for latency
    if time.time() - start > 3.5:
        # Fallback to a simple forward/no-boost
        W, H, board, my_trail, _, my_boosts, head, cur_dir, occupied, is_free = read_pov(player_number, state)
        safe = [d for d in DIRS if d != OPP[cur_dir] and is_free(step_cell(head, d, W, H))]
        mv = {Direction.UP:"UP", Direction.DOWN:"DOWN", Direction.LEFT:"LEFT", Direction.RIGHT:"RIGHT"}[(safe or [cur_dir])[0]]
        res = {"move": mv}

    return jsonify(res), 200

@app.post("/end")
def end_game():
    data = request.get_json(silent=True) or {}
    with game_lock:
        _update_local_game_from_post(data)
    print("[agent] Game ended:", data.get("result", "UNKNOWN"))
    return jsonify({"status": "acknowledged"}), 200

# alias for older pipelines if needed
@app.post("/end-game")
def end_game_alias():
    return end_game()

# ---------------------------
# Boot
# ---------------------------
if __name__ == "__main__":
    load_model()  # load CPU weights
    port = int(os.environ.get("PORT", "5009"))
    print(f"[agent] Starting {AGENT_NAME} ({PARTICIPANT}) on port {port} (CPU inference)")
    app.run(host="0.0.0.0", port=port, debug=False)