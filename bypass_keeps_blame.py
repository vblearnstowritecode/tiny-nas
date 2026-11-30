"""Day 10: a bypass keeps blame loud through many blocks.

One block, with a bypass:

    in ──┬──[x w]──┐
         │        (+) ──> out        out = w*in + in
         └──copy──┘

Walking back, blame reaches the plus sign and is copied onto both roads.
    weight road:  blame x w
    bypass road:  blame x 1
They add up, so each block multiplies the blame by (1 + w).
Without the bypass, each block multiplies it by w alone.

Example: one block, w = 0.5, x = 2, target 1
    y = 1 + 2 = 3, loss 4, y's blame 4
    x's blame = 4 x 0.5 + 4 x 1 = 6
"""


def run_blocks(weights, start, bypass):
    """Run forward. Returns the number at every spot.

    Spot 0 is the input, the last spot is the output y.
    Example: weights [0.5], start 2, bypass on -> [2, 3]
    """
    values = [start]
    value = start
    for w in weights:
        if bypass:
            value = w * value + value  # weight road + copy road
        else:
            value = w * value  # weight road only
        values.append(value)
    return values


def loss_of(y, target):
    """Squared miss. Example: y 3, target 1 -> 4"""
    return (y - target) ** 2


def blame_backward(weights, start, target, bypass):
    """Walk back once. Returns the blame at every spot (spot 0 = input).

    Example: weights [0.5], start 2, target 1, bypass on -> [6, 4]
    """
    y = run_blocks(weights, start, bypass)[-1]
    carried = 2 * (y - target)  # y's blame
    blames = [carried]
    for w in reversed(weights):  # last block first
        if bypass:
            carried = carried * (1 + w)  # two roads add
        else:
            carried = carried * w  # one road
        blames.append(carried)
    blames.reverse()  # so spot 0 is the input again
    return blames


def blame_by_nudge(weights, start, target, bypass, spot, nudge=0.001):
    """Same blame, measured: bump one spot, rerun to the end, watch the loss."""
    values = run_blocks(weights, start, bypass)
    blocks_after = weights[spot:]  # the blocks still ahead of this spot
    y_before = run_blocks(blocks_after, values[spot], bypass)[-1]
    y_after = run_blocks(blocks_after, values[spot] + nudge, bypass)[-1]
    change = loss_of(y_after, target) - loss_of(y_before, target)
    return change / nudge


def knob_blames(weights, start, target, bypass):
    """Blame on each knob = blame at its block's output x number flowing in.

    Example: weights [0], start 2, target 1, bypass on
        blame at output 2, number in 2 -> knob blame [4]
    """
    values = run_blocks(weights, start, bypass)
    spot_blames = blame_backward(weights, start, target, bypass)
    blames = []
    for i in range(len(weights)):
        blames.append(spot_blames[i + 1] * values[i])
    return blames


def train(weights, start, target, bypass, slice_size, rounds):
    """The race: run, walk blame back, turn every knob. Repeat.

    Returns the machine's answer y after every round (round 0 = before).
    """
    weights = list(weights)  # copy, so we don't change the caller's list
    answers = [run_blocks(weights, start, bypass)[-1]]
    for _ in range(rounds):
        blames = knob_blames(weights, start, target, bypass)
        for i in range(len(weights)):
            weights[i] = weights[i] - slice_size * blames[i]
        answers.append(run_blocks(weights, start, bypass)[-1])
    return answers


MACHINES = [
    ("A  no bypass, w = 0.5", 0.5, False),
    ("B  bypass,    w = 0.5", 0.5, True),
    ("C  bypass,    w = 0  ", 0.0, True),
]


if __name__ == "__main__":
    x, target, n_blocks = 2, 1, 10

    print("Part 1: blame at every spot, 10 blocks, x = 2, target 1")
    print("        (spot 10 is y, spot 0 is the input x)\n")
    print("spot" + "".join(f"{name:>26}" for name, _, _ in MACHINES))
    tables = [blame_backward([w] * n_blocks, x, target, bypass)
              for _, w, bypass in MACHINES]
    for spot in reversed(range(n_blocks + 1)):
        row = "".join(f"{t[spot]:26.4f}" for t in tables)
        print(f"{spot:4d}{row}")

    print("\nStart blame / end blame (what 10 blocks did to it):")
    for (name, _, _), t in zip(MACHINES, tables):
        print(f"   {name}:  x {t[0] / t[-1]:.4g}")

    print("\nNudge check at the input (spot 0), nudge 0.001:")
    for (name, w, bypass), t in zip(MACHINES, tables):
        measured = blame_by_nudge([w] * n_blocks, x, target, bypass, spot=0)
        print(f"   {name}:  walk back {t[0]:.4f}   nudge {measured:.4f}")

    print("\nPart 2: the race. Turn 2 into 1. Slice 0.01, 100 rounds.")
    a = train([0.5] * n_blocks, x, target, bypass=False,
              slice_size=0.01, rounds=100)
    c = train([0.0] * n_blocks, x, target, bypass=True,
              slice_size=0.01, rounds=100)
    print("   round     A (no bypass)     C (bypass, w 0)")
    for r in [0, 1, 2, 5, 10, 50, 100]:
        print(f"   {r:5d}  {a[r]:16.4f}  {c[r]:18.4f}")

    print("\nCan A catch up with a bigger slice? (answer after 100 rounds)")
    for s in [0.1, 0.5, 1]:
        a_big = train([0.5] * n_blocks, x, target, False, s, 100)
        y = a_big[-1]
        if y != y or abs(y) > 1e6:  # nan (y != y) or huge: numbers overflowed
            print(f"   slice {s:4}:  A blew up")
        else:
            print(f"   slice {s:4}:  A says {y:.4f}")
