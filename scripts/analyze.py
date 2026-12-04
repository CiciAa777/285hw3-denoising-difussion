"""Export loss curves and controlled-comparison figures."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.analyze import main


if __name__ == "__main__":
    main()
