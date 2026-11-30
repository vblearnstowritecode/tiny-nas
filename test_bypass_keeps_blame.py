"""Tests for bypass_keeps_blame.py. Each test prints PASS or FAIL."""

from bypass_keeps_blame import (blame_backward, blame_by_nudge, knob_blames,
                                loss_of, run_blocks, train)

passed = 0
failed = 0


def check(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}")


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


def close_ratio(a, b, tol=0.01):
    """Within 1 percent of each other (for big numbers)."""
    return abs(a - b) <= tol * abs(b)


# --- the one-block lesson: x 2, w 0.5, target 1 ---
check("one block forward: [2, 3]", run_blocks([0.5], 2, True) == [2, 3])
check("one block, loss 4", loss_of(3, 1) == 4)
check("one block blames: x 6, y 4",
      blame_backward([0.5], 2, 1, True) == [6, 4])
check("without bypass: y = 1, so x's blame = 2 x (1-1) x 0.5 = 0",
      blame_backward([0.5], 2, 1, False) == [0, 0])
check("the sum rule: 6 = 4 x 0.5 (top) + 4 x 1 (bypass)",
      4 * 0.5 + 4 * 1 == blame_backward([0.5], 2, 1, True)[0])
check("nudge x by 0.1 -> y moves 0.15 (0.05 top + 0.1 bypass)",
      close(run_blocks([0.5], 2.1, True)[-1] - 3, 0.15))
check("one block nudge check ~ 6",
      close(blame_by_nudge([0.5], 2, 1, True, spot=0), 6, tol=0.01))

# --- the two-block picture from the lesson: y's blame 4 -> 6 -> 9 ---
# We need y = 3 with two blocks of 0.5: start x = 3 / 1.5 / 1.5 = 4/3
two = blame_backward([0.5, 0.5], 4 / 3, 1, True)
check("two blocks: 4 -> 6 -> 9", close(two[2], 4) and close(two[1], 6)
      and close(two[0], 9))

# --- forward shapes ---
check("spots = blocks + 1", len(run_blocks([0.5] * 10, 2, True)) == 11)
check("spot 0 is the input", run_blocks([0.5] * 10, 2, True)[0] == 2)
check("no bypass, 10 x 0.5: y = 2/1024",
      close(run_blocks([0.5] * 10, 2, False)[-1], 2 / 1024))
check("bypass, w 0: every spot is a pure copy",
      run_blocks([0] * 10, 2, True) == [2] * 11)
check("bypass, 10 x 0.5: y = 2 x 1.5^10",
      close(run_blocks([0.5] * 10, 2, True)[-1], 2 * 1.5 ** 10))

# --- machine A: fades ---
A = blame_backward([0.5] * 10, 2, 1, False)
check("A: start/end = 0.5^10 ~ 0.001", close(A[0] / A[-1], 0.5 ** 10))
check("A: blame shrinks at every step back",
      all(abs(e) < abs(l) for e, l in zip(A, A[1:])))
check("A: start blame tiny (|blame| < 0.002)", abs(A[0]) < 0.002)

# --- machine B: explodes ---
B = blame_backward([0.5] * 10, 2, 1, True)
check("B: start/end = 1.5^10 ~ 57.7", close(B[0] / B[-1], 1.5 ** 10))
check("B: blame grows at every step back",
      all(e > l for e, l in zip(B, B[1:])))
check("B: start blame over 10,000", B[0] > 10000)

# --- machine C: steady ---
C = blame_backward([0] * 10, 2, 1, True)
check("C: every spot has blame 2", all(b == 2 for b in C))
check("C: still steady over 100 blocks",
      all(b == 2 for b in blame_backward([0] * 100, 2, 1, True)))

# --- small w is close to steady ---
small = blame_backward([0.05] * 10, 2, 1, True)
check("w 0.05: start/end = 1.05^10 ~ 1.6",
      close(small[0] / small[-1], 1.05 ** 10))
check("w 0.05 is between C (steady) and B (explodes)",
      C[0] / C[-1] < small[0] / small[-1] < B[0] / B[-1])

# --- negative w with a bypass fades again (1 + w < 1) ---
neg = blame_backward([-0.5] * 10, 2, 1, True)
check("bypass, w -0.5: multiplier 0.5 per block, fades like A",
      close(neg[0] / neg[-1], 0.5 ** 10))

# --- the bypass multiplier is 1 + w; plain chain is w ---
for w in [0.1, 0.3, 1.0]:
    with_b = blame_backward([w] * 5, 2, 1, True)
    without = blame_backward([w] * 5, 2, 1, False)
    check(f"w {w}: bypass multiplier per block = 1 + w",
          close(with_b[0] / with_b[1], 1 + w))
    check(f"w {w}: plain multiplier per block = w",
          close(without[0] / without[1], w))

# --- edge: y already on target -> no blame anywhere ---
check("y on target (bypass, w 0, x 1): all blames 0",
      blame_backward([0] * 10, 1, 1, True) == [0] * 11)
check("negative input works: x -2, w 0 -> y blame 2 x (-2-1) = -6",
      blame_backward([0] * 3, -2, 1, True) == [-6] * 4)

# --- nudge check agrees at every spot, all three machines ---
for name, w, bypass in [("A", 0.5, False), ("B", 0.5, True), ("C", 0, True)]:
    walk = blame_backward([w] * 10, 2, 1, bypass)
    ok = True
    for spot in range(10):
        measured = blame_by_nudge([w] * 10, 2, 1, bypass, spot)
        if not (close(measured, walk[spot], tol=0.01)
                or close_ratio(measured, walk[spot])):
            ok = False
    check(f"{name}: walk back = nudge at every spot", ok)

# --- knob blames: blame at output x number flowing in ---
check("C one block: knob blame = 2 x 2 = 4",
      knob_blames([0], 2, 1, True) == [4])
check("C 10 blocks: every knob blame is 4",
      knob_blames([0] * 10, 2, 1, True) == [4] * 10)
first_A = knob_blames([0.5] * 10, 2, 1, False)[0]
check("A: first knob blame ~ -0.0078 (a whisper)",
      close(first_A, -0.0078, tol=0.0001))


def knob_by_nudge(weights, i, bypass, nudge=1e-6):
    bumped = list(weights)
    bumped[i] += nudge
    before = loss_of(run_blocks(weights, 2, bypass)[-1], 1)
    after = loss_of(run_blocks(bumped, 2, bypass)[-1], 1)
    return (after - before) / nudge


for name, w, bypass in [("A", 0.5, False), ("C", 0.0, True)]:
    ws = [w] * 10
    kb = knob_blames(ws, 2, 1, bypass)
    check(f"{name}: knob blames match a nudge on each knob",
          all(close(kb[i], knob_by_nudge(ws, i, bypass), tol=1e-3)
              for i in range(10)))
mixed = [0.1, -0.2, 0.3, 0.0, 0.05]
check("mixed knobs, bypass: knob blames match nudges",
      all(close(knob_blames(mixed, 2, 1, True)[i],
                knob_by_nudge(mixed, i, True), tol=1e-3) for i in range(5)))

# --- the race ---
a = train([0.5] * 10, 2, 1, False, slice_size=0.01, rounds=100)
c = train([0.0] * 10, 2, 1, True, slice_size=0.01, rounds=100)
check("race: 101 answers (round 0 + 100 rounds)", len(a) == 101)
check("race: A starts at 0.002, C at 2",
      close(a[0], 2 / 1024) and c[0] == 2)
check("race: C reaches 1 (within 0.001)", abs(c[-1] - 1) < 0.001)
check("race: A still far away (below 0.01)", a[-1] < 0.01)
check("race: C gets within 0.05 of 1 by round 10", abs(c[10] - 1) < 0.05)
check("race: A moves a little in the right direction", a[-1] > a[0])
check("train does not change the caller's weights",
      (lambda ws: (train(ws, 2, 1, True, 0.01, 5), ws)[1])([0.0] * 3)
      == [0.0] * 3)
check("zero rounds: just the starting answer",
      train([0.0] * 3, 2, 1, True, 0.01, 0) == [2])
check("already on target: nothing moves",
      train([0.0] * 3, 1, 1, True, 0.1, 10) == [1] * 11)

# --- a bigger slice does not rescue A ---
a_01 = train([0.5] * 10, 2, 1, False, 0.1, 100)
check("A, slice 0.1: crawls for 50 rounds (still below 0.01)",
      a_01[50] < 0.01)
a_05 = train([0.5] * 10, 2, 1, False, 0.5, 100)[-1]
check("A, slice 0.5: blows up", a_05 != a_05 or abs(a_05) > 1e6)

print(f"\n{passed} passed, {failed} failed")
