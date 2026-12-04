import os
import sys
import unittest

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

if __name__ == "__main__":
    names = []
    for arg in sys.argv[1:]:
        if arg.startswith("--fuzz="):
            os.environ["WAVE_FUZZ"] = arg[7:]
        else:
            names.append(arg)
    names = names or sorted(f[:-3] for f in os.listdir(HERE) if f.startswith("test_") and f.endswith(".py"))
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    sys.exit(not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful())
