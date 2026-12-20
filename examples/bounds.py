"""Synthetic five-specimen example. Run with python examples/bounds.py."""

from scpathaudit.bounds import recovery_bounds


def main():
    for layout, step in [
        ("row", [1, 1, 0.5, 0.5, 1, 1]),
        ("diagonal", [1, 0.5, 0.5, 1, 1, 1]),
    ]:
        result = recovery_bounds(
            left=["A", "A", "B", "B", "C", "C"],
            right=["X", "Y", "X", "Y", "X", "Y"],
            d=[2, 2, 2, 2, 4, 4],
            raw=[1, 1, 1, 1, 3, 3],
            step=step,
        )
        print(layout, {key: result[key] for key in ("pair_skill", "joint_skill", "joint_l2")})


if __name__ == "__main__":
    main()
