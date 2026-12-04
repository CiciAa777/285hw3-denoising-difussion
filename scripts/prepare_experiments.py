"""Write baseline-derived experiment configurations."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.experiments import main


if __name__ == "__main__":
    main()
