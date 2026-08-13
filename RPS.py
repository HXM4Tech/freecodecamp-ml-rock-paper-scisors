import numpy as np

POSSIBILITIES = ["R", "P", "S"]
POSSIBILITIES_MAP = {"R": 0, "P": 1, "S": 2}

WINNING_MOVES = ["P", "S", "R"]

def player(prev_play, opponent_history=[]):
    prev_play = POSSIBILITIES_MAP.get(prev_play, -1)

    if prev_play > -1:
        opponent_history.append(prev_play)
    else:
        opponent_history.clear()

    # TRAINING
    np_opponent_history = np.array(opponent_history, dtype=np.int32)

    next_moves_freq = {}

    for i in range(np_opponent_history.size - 1):
        for pattern_length in range(1, 5):
            if i - pattern_length + 1 < 0:
                break

            history_hash = 0

            for j in range(pattern_length):
                history_hash += (np_opponent_history[i-j] + 1) * (4 ** j)

            if history_hash not in next_moves_freq:
                next_moves_freq[history_hash] = np.zeros(3, dtype=np.int32)
        
            next_moves_freq[history_hash][np_opponent_history[i + 1]] += 1


    # INFERENCE
    l = min(4, np_opponent_history.size - 1)

    idx = -1
    while idx not in next_moves_freq and l > 0:
        idx = 0

        for i in range(l):
            idx += (np_opponent_history[-1 - i] + 1) * (4 ** i)

        l -= 1

    if idx not in next_moves_freq:
        if prev_play > -1:
            return WINNING_MOVES[prev_play]
        
        return POSSIBILITIES[0]

    next_move_freq = next_moves_freq[idx]
    
    predicted_next_move = np.argmax(next_move_freq)
    return WINNING_MOVES[predicted_next_move]

    
