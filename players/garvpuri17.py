
import os
import sys
import time
import numpy as np
from flask import Flask, request, jsonify
from threading import Lock

from player_utils.garvpuri17.tron_engine import TronEngine
from case_closed_game import Direction

app = Flask(__name__)

PARTICIPANT = "AlphaTronTeam"
AGENT_NAME = "AlphaTronV3"  # final tournament version

game_lock = Lock()
LAST_STATE = {}
engine = None

WIDTH = 20
HEIGHT = 18


def initialize_engine():
    global engine
    if engine is None:
        print("Initializing TronEngine...", file=sys.stderr)
        engine = TronEngine()
        print("Engine ready!", file=sys.stderr)


@app.route("/", methods=["GET"])
def info():
    return jsonify({"participant": PARTICIPANT, "agent_name": AGENT_NAME}), 200


@app.route("/send-state", methods=["POST"])
def receive_state():
    data = request.get_json()
    if not data:
        return jsonify({"error": "no json body"}), 400

    with game_lock:
        LAST_STATE.clear()
        LAST_STATE.update(data)

    return jsonify({"status": "state received"}), 200


@app.route("/send-move", methods=["GET"])
def send_move():
    initialize_engine()

    player_number = request.args.get("player_number", default=1, type=int)
    turn_count = request.args.get("turn_count", default=0, type=int)

    with game_lock:
        state = dict(LAST_STATE)

    try:
        start_time = time.time()

        board_list = state.get("board", [[0] * WIDTH for _ in range(HEIGHT)])
        board = np.array(board_list, dtype=int)

        # trails
        my_trail = state.get(f"agent{player_number}_trail", [])
        opp_trail = state.get(f"agent{3 - player_number}_trail", [])

        # defaults from game spec
        default_my = (1, 2) if player_number == 1 else (17, 15)
        default_opp = (17, 15) if player_number == 1 else (1, 2)

        # positions
        my_pos = tuple(my_trail[-1]) if my_trail else default_my
        opp_pos = tuple(opp_trail[-1]) if opp_trail else default_opp

        # VALIDATE positions (just in case judge sent weird state)
        if not (0 <= my_pos[0] < WIDTH and 0 <= my_pos[1] < HEIGHT):
            print(f"WARNING: invalid my_pos {my_pos}, using default", file=sys.stderr)
            my_pos = default_my
        if not (0 <= opp_pos[0] < WIDTH and 0 <= opp_pos[1] < HEIGHT):
            print(f"WARNING: invalid opp_pos {opp_pos}, using default", file=sys.stderr)
            opp_pos = default_opp

        my_boosts = state.get(f"agent{player_number}_boosts", 3)
        opp_boosts = state.get(f"agent{3 - player_number}_boosts", 3)

        my_length = len(my_trail)
        opp_length = len(opp_trail)

        # detect current direction from last 2 trail points
        current_direction = Direction.RIGHT if player_number == 1 else Direction.LEFT
        if len(my_trail) >= 2:
            prev = my_trail[-2]
            curr = my_trail[-1]
            dx = curr[0] - prev[0]
            dy = curr[1] - prev[1]

            # torus wrap fix
            if abs(dx) > 10:  # width=20
                dx = 1 if dx < 0 else -1
            if abs(dy) > 9:   # height=18
                dy = 1 if dy < 0 else -1

            if dx == 1 and dy == 0:
                current_direction = Direction.RIGHT
            elif dx == -1 and dy == 0:
                current_direction = Direction.LEFT
            elif dx == 0 and dy == 1:
                current_direction = Direction.DOWN
            elif dx == 0 and dy == -1:
                current_direction = Direction.UP

        # you said judge TIMEOUT = 4s (your local), so we use ~80% of that
        move_direction, use_boost = engine.decide_move(
            board=board,
            my_pos=my_pos,
            opp_pos=opp_pos,
            my_trail=my_trail,
            opp_trail=opp_trail,
            current_direction=current_direction,
            my_boosts=my_boosts,
            opp_boosts=opp_boosts,
            turn_count=turn_count,
            my_length=my_length,
            opp_length=opp_length,
            time_limit=3.2,  # 80% of 4s
        )

        dir_map = {
            Direction.UP: "UP",
            Direction.DOWN: "DOWN",
            Direction.LEFT: "LEFT",
            Direction.RIGHT: "RIGHT",
        }

        move_str = dir_map[move_direction]
        if use_boost:
            move_str += ":BOOST"

        elapsed = time.time() - start_time
        print(f"Turn {turn_count}: {move_str} ({elapsed:.3f}s)", file=sys.stderr)

        return jsonify({"move": move_str}), 200

    except Exception as e:
        print(f"ERROR in send_move: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

        # try to continue current direction if possible
        try:
            my_trail = state.get(f"agent{player_number}_trail", [])
            if len(my_trail) >= 2:
                prev, curr = my_trail[-2], my_trail[-1]
                dx = curr[0] - prev[0]
                dy = curr[1] - prev[1]

                if abs(dx) > 10:
                    dx = 1 if dx < 0 else -1
                if abs(dy) > 9:
                    dy = 1 if dy < 0 else -1

                rev_map = {
                    (0, -1): "UP",
                    (0, 1): "DOWN",
                    (-1, 0): "LEFT",
                    (1, 0): "RIGHT",
                }
                safe_move = rev_map.get((dx, dy), "RIGHT")
                return jsonify({"move": safe_move}), 200
        except Exception:
            pass

        # worst-case fallback
        return jsonify({"move": "RIGHT"}), 200


@app.route("/end", methods=["POST"])
def end_game():
    data = request.get_json()
    if data:
        result = data.get("result", "UNKNOWN")
        print(f"\nGAME OVER: {result}\n", file=sys.stderr)
    return jsonify({"status": "acknowledged"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5008"))
    print(f"Starting {AGENT_NAME} on port {port}...")
    initialize_engine()
    app.run(host="0.0.0.0", port=port, debug=False)
