"""Tests for best_direction.py. Each test prints PASS or FAIL."""

import math

from best_direction import (best_compass_angle, gradient_angle, loss_at,
                            predicted_drop, race, real_drop, ruler_length,
                            step_toward)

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


def close(a, b, tol=1e-3):
    return abs(a - b) < tol


# --- the machine ---
check("start loss is 4", loss_at(3, 0.5) == 4)
check("west 0.1: loss 3.61", close(loss_at(2.9, 0.5), 3.61))
check("south 0.1: loss 1.96", close(loss_at(3, 0.4), 1.96))

# --- every step in the race is exactly 0.1 long ---
r = race(0.1)
for name, (m1, m2) in r.items():
    check(f"{name}: ruler length 0.1", close(ruler_length(m1, m2), 0.1, 1e-9))
check("diagonal moves 0.0707 each", close(r["(c) diagonal"][0], 0.0707, 1e-4))
check("blames step keeps ratio 1 : 6", close(r["(d) blames"][1] / r["(d) blames"][0], 6, 1e-9))
check("plain sums differ (diagonal 0.141)", close(sum(r["(c) diagonal"]), 0.1414, 1e-4))

# --- Avi's table: predicted and real drops ---
check("predicted west 0.40", close(predicted_drop(*r["(a) west"]), 0.40))
check("predicted south 2.40", close(predicted_drop(*r["(b) south"]), 2.40))
check("predicted diagonal 1.98", close(predicted_drop(*r["(c) diagonal"]), 1.98, 1e-2))
check("predicted blames 2.43", close(predicted_drop(*r["(d) blames"]), 2.433, 1e-3))
check("real west 0.39", close(real_drop(*r["(a) west"]), 0.39))
check("real south 2.04", close(real_drop(*r["(b) south"]), 2.04))
check("real diagonal 1.70", close(real_drop(*r["(c) diagonal"]), 1.7047, 1e-3))
check("real blames 2.05", close(real_drop(*r["(d) blames"]), 2.0541, 1e-3))

# --- the winner ---
for size in [0.1, 0.01, 0.001]:
    rr = race(size)
    winner = max(rr, key=lambda k: real_drop(*rr[k]))
    check(f"size {size}: blames step wins the real race", winner == "(d) blames")
    winner_p = max(rr, key=lambda k: predicted_drop(*rr[k]))
    check(f"size {size}: blames step wins the predicted race", winner_p == "(d) blames")
check("south is a close second at 0.1 (1.96 vs 1.95)",
      0 < real_drop(*r["(d) blames"]) - real_drop(*r["(b) south"]) < 0.02)

# --- predicted drop for the blames step = size x gradient length ---
for size in [0.1, 0.01]:
    check(f"size {size}: best predicted = size x 24.33",
          close(predicted_drop(*race(size)["(d) blames"]), size * math.hypot(4, 24), 1e-9))

# --- any other same-size step predicts less (the guarantee, checked on 360 angles) ---
best_pred = predicted_drop(*step_toward(4, 24, 0.1))
never_beaten = all(
    predicted_drop(0.1 * math.cos(math.radians(a)), 0.1 * math.sin(math.radians(a)))
    <= best_pred + 1e-12
    for a in range(360)
)
check("no compass direction predicts more than the blames step", never_beaten)

# --- the wasted direction (24, -4) changes the prediction by zero ---
check("wasted direction: 4 x 24 + 24 x (-4) = 0", predicted_drop(24, -4) == 0)

# --- compass sweep: best angle closes in on the gradient angle ---
check("gradient angle is about 80.54", close(gradient_angle(), 80.538, 1e-3))
gaps = [abs(best_compass_angle(s)[0] - gradient_angle()) for s in [0.1, 0.01, 0.001]]
check("gap at 0.1 is about 1.8 degrees", 1.5 < gaps[0] < 2.1)
check("gap shrinks as steps shrink", gaps[0] > gaps[1] > gaps[2])
check("gap at 0.001 under 0.05 degrees", gaps[2] < 0.05)
check("best real drop at 0.1 is 1.9451 loss (just under 1.9459)",
      close(4 - best_compass_angle(0.1)[1], 1.9451, 1e-3))

# --- effects add for tiny moves, not big ones ---
def effects(m):
    a = loss_at(3 + m, 0.5) - 4
    b = loss_at(3, 0.5 + m) - 4
    both = loss_at(3 + m, 0.5 + m) - 4
    return a, b, both

a, b, both = effects(0.001)
check("tiny: w1 alone 0.0040", close(a, 0.004, 1e-5))
check("tiny: w2 alone 0.0240", close(b, 0.024, 1e-4))
check("tiny: added is within 0.0001 of both at once", abs((a + b) - both) < 1e-4)
a, b, both = effects(1)
check("big: w1 alone 5", close(a, 5))
check("big: w2 alone 60", close(b, 60))
check("big: both at once 117, not 65", close(both, 117) and not close(a + b, both))

# --- edge cases ---
check("zero-size step drops nothing", real_drop(*step_toward(4, 24, 0)) == 0)
check("step uphill raises the loss", real_drop(*step_toward(-4, -24, 0.1)) < 0)
check("level-line step barely changes loss (0.1)", abs(real_drop(*step_toward(24, -4, 0.1))) < 0.03)

print(f"\n{passed} passed, {failed} failed")
