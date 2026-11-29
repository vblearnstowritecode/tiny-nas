"""Day 9: for a step of a fixed size, the gradient's direction drops the loss the most.

The machine (same as Day 8):

    x --[x w1]--> h --[x w2]--> y      target
    2      3      6     0.5     3        1

    loss = (y - target)^2 = 4
    blames (the gradient): w1 -> 4, w2 -> 24

The race: four steps, all exactly 0.1 long (measured with a ruler).
They differ only in DIRECTION.

    (a) west      only w1 goes down
    (b) south     only w2 goes down
    (c) diagonal  both go down the same amount
    (d) blames    w1 and w2 go down in the ratio 4 : 24
"""

import math

X, W1, W2, TARGET = 2, 3, 0.5, 1
BLAME_W1, BLAME_W2 = 4, 24


def loss_at(w1, w2):
    """Run the machine and score it: (y - target)^2."""
    y = X * w1 * w2
    return (y - TARGET) ** 2


def ruler_length(move1, move2):
    """Straight-line length of a step: square, add, square root."""
    return math.sqrt(move1 ** 2 + move2 ** 2)


def step_toward(share1, share2, size):
    """A step of length `size`, pointing down, split in the ratio share1 : share2.
    Example: shares (1, 1) and size 0.1 -> both weights move 0.0707."""
    length = ruler_length(share1, share2)
    return size * share1 / length, size * share2 / length


def predicted_drop(move1, move2):
    """Blames say: drop = 4 x (w1 move) + 24 x (w2 move). True only for tiny steps."""
    return BLAME_W1 * move1 + BLAME_W2 * move2


def real_drop(move1, move2):
    """Actually take the step (weights go DOWN) and measure the drop."""
    return loss_at(W1, W2) - loss_at(W1 - move1, W2 - move2)


def race(size):
    """The four contestants, each a step of length `size`."""
    return {
        "(a) west":     step_toward(1, 0, size),
        "(b) south":    step_toward(0, 1, size),
        "(c) diagonal": step_toward(1, 1, size),
        "(d) blames":   step_toward(BLAME_W1, BLAME_W2, size),
    }


def best_compass_angle(size, slices=36000):
    """Try every direction on the compass. Return (angle in degrees, real drop).
    Angle 0 = only w1 moves, angle 90 = only w2 moves."""
    best_angle, best_drop = 0, -math.inf
    for i in range(slices):
        angle = 360 * i / slices
        move1 = size * math.cos(math.radians(angle))
        move2 = size * math.sin(math.radians(angle))
        drop = real_drop(move1, move2)
        if drop > best_drop:
            best_angle, best_drop = angle, drop
    return best_angle, best_drop


def gradient_angle():
    """Direction of the blames (4, 24) on the same compass: about 80.5 degrees."""
    return math.degrees(math.atan2(BLAME_W2, BLAME_W1))


if __name__ == "__main__":
    print(f"Start: w1 {W1}, w2 {W2}, loss {loss_at(W1, W2)}."
          f" Blames: w1 {BLAME_W1}, w2 {BLAME_W2}.")

    print("\n1) The race. Every step is 0.1 long. Which drops the loss most?")
    print("   option         w1 move  w2 move  length  predicted  real   loss after")
    for name, (m1, m2) in race(0.1).items():
        print(f"   {name:<13}  {m1:7.3f}  {m2:7.3f}  {ruler_length(m1, m2):6.3f}"
              f"  {predicted_drop(m1, m2):9.2f}  {real_drop(m1, m2):5.2f}"
              f"  {loss_at(W1 - m1, W2 - m2):6.2f}")
    print("   (d) wins: the step that splits like the blames, 4 : 24.")

    print("\n2) Try every compass direction. Where is the very best one?")
    print(f"   the blames point at {gradient_angle():.1f} degrees")
    print("   step size   best angle   gap")
    for size in [0.1, 0.01, 0.001]:
        angle, _ = best_compass_angle(size)
        print(f"   {size:<9}   {angle:10.2f}   {angle - gradient_angle():5.2f}")
    print("   Small steps: the best direction IS the blames' direction.")
    print("   Big steps: the bowl bends, and the best direction drifts a little.")

    print("\n3) Do the two weights' effects just add up?")
    print("   move each   w1 alone   w2 alone   added    both at once")
    for m in [0.001, 0.1, 1]:
        alone1 = loss_at(W1 + m, W2) - loss_at(W1, W2)
        alone2 = loss_at(W1, W2 + m) - loss_at(W1, W2)
        both = loss_at(W1 + m, W2 + m) - loss_at(W1, W2)
        print(f"   {m:<9}   {alone1:8.4f}   {alone2:8.4f}   {alone1 + alone2:6.4f}"
              f"   {both:8.4f}")
    print("   Tiny moves: yes. Big moves: no. That is why the blames only")
    print("   promise anything for SMALL steps.")
