"""Launch the TORCH desktop (1D, 2D and 3D in one native window).

    python python/torchGui.py            # opens with a 2D setup
    python python/torchGui.py --dim 1    # opens with the Sod tube
    python python/torchGui.py --load out/run.h5
"""

import argparse

from desktop.app import SimulationApp


def main(argv=None):
    parser = argparse.ArgumentParser(description="TORCH desktop")
    parser.add_argument("--dim", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--load", help="checkpoint or .series.json to open")
    args = parser.parse_args(argv)
    app = SimulationApp(args.dim)
    if args.load:
        app.load(args.load, series=args.load.endswith(".series.json"))
    app.mainloop()


if __name__ == "__main__":
    main()
