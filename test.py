"""Independent competition test. Default: require at least 90% wins."""
import sys
from multiprocessing import freeze_support
from evaluate_parallel import main

if __name__ == "__main__":
    freeze_support()
    if not any(x=="--require-win-rate" or x.startswith("--require-win-rate=") for x in sys.argv[1:]):
        sys.argv.extend(["--require-win-rate","0.90"])
    main()
