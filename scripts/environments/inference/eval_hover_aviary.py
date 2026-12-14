"""Mean HoverAviary return of the unedited tied policy over seeds 0, 1 and 2."""

import numpy as np

from halo.trainers.weight_edit.hover import mean_episode_return


def main() -> None:
    value = mean_episode_return(np.zeros(12), seeds=(0, 1, 2))
    print(f"mean_return {value:.2f}")


if __name__ == "__main__":
    main()
