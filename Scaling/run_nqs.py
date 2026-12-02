"""Fit one architecture and seed with the scaling-study Adam schedule."""
import argparse

from nqs_training import count, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--kernel", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--objective", choices=("amplitude_sse", "infidelity"), default="amplitude_sse")
    parser.add_argument("--updates", type=int, default=100000,
                        help="Stop at this update of the fixed 100,000-update schedule")
    args = parser.parse_args()
    if args.length not in range(5, 22, 2) or not 2 <= args.kernel < args.length:
        parser.error("choose an odd length from 5 to 21 and a kernel from 2 to L-1")
    if args.width < 1 or not 1 <= args.updates <= 100000:
        parser.error("width must be positive and updates must be between 1 and 100000")
    print(f"L={args.length} k={args.kernel} h={args.width} "
          f"P={count(args.length,args.kernel,args.width)} seed={args.seed}", flush=True)
    for limit in range(10000, args.updates, 10000):
        fit((args.length, args.kernel, args.width, args.seed, limit, args.device), objective=args.objective)
    fit((args.length, args.kernel, args.width, args.seed, args.updates, args.device), objective=args.objective)


if __name__ == "__main__":
    main()
