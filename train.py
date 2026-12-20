"""Repository training entry point; see python train.py --help."""
from multiprocessing import freeze_support
from train_gpu import main

if __name__ == "__main__":
    freeze_support()
    main()
