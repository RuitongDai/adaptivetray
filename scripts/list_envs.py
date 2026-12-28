"""List AdaptiveTray Gym IDs and associated configuration classes."""

import gymnasium as gym

from adaptivetray.tasks import TASK_IDS

for task_id in TASK_IDS:
    entries = gym.spec(task_id).kwargs
    print(task_id, *(value.split(":")[-1] for value in entries.values()), sep="  ")
