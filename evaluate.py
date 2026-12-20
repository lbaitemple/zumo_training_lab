"""Repository CPU MuJoCo evaluation entry point."""
from multiprocessing import freeze_support
from evaluate_parallel import main

if __name__ == "__main__":
    freeze_support()
    main()
