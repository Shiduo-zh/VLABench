import os

os.environ["VLABENCH_ROOT"] = "/raid/jade/.cache/data/vlabench"
import numpy as np
import os
import mediapy as media
from VLABench.robots import *
from VLABench.tasks import *
from VLABench.envs import load_env
from PIL import Image
task_name = "texas_holdem"
env = load_env(task_name)
env.reset()

# save image
image = env.render(camera_id=2, height=640, width=640)
Image.fromarray(image).save("texas_holdem.png")



expert_skill_sequence = env.get_expert_skill_sequence()

def extract_subtask_descriptions(skill_sequence):
    """
    Extract human-readable subtask descriptions from expert skill sequence.
    
    Args:
        skill_sequence: List of functools.partial objects representing skills
        
    Returns:
        List of dictionaries with subtask information
    """
    import functools
    subtasks = []
    
    for i, skill_partial in enumerate(skill_sequence):
        # Get function name
        func = skill_partial.func
        func_name = func.__name__ if hasattr(func, '__name__') else str(func).split('.')[-1]
        
        # Get keyword arguments
        kwargs = skill_partial.keywords if hasattr(skill_partial, 'keywords') else {}
        
        # Build description from function name
        base_desc = func_name.replace('_', ' ').title()
        
        # Extract target information
        target_info = []
        if 'target_entity_name' in kwargs:
            target_info.append(f"entity '{kwargs['target_entity_name']}'")
        if 'target_container_name' in kwargs:
            target_info.append(f"container '{kwargs['target_container_name']}'")
        if 'target_pos' in kwargs and kwargs['target_pos'] is not None:
            target_info.append(f"position {kwargs['target_pos']}")
        
        # Add additional parameters
        extra_params = []
        if 'lift_height' in kwargs:
            extra_params.append(f"height={kwargs['lift_height']:.2f}m")
        if 'pull_distance' in kwargs:
            extra_params.append(f"distance={kwargs['pull_distance']:.2f}m")
        if 'push_distance' in kwargs:
            extra_params.append(f"distance={kwargs['push_distance']:.2f}m")
        if 'gripper_state' in kwargs:
            gripper_state = kwargs['gripper_state']
            if isinstance(gripper_state, np.ndarray):
                if np.allclose(gripper_state, 0):
                    extra_params.append("gripper=closed")
                elif np.allclose(gripper_state, 0.04):
                    extra_params.append("gripper=open")
        
        # Combine description
        description = base_desc
        if target_info:
            description += " " + ", ".join(target_info)
        if extra_params:
            description += " (" + ", ".join(extra_params) + ")"
        
        subtask_info = {
            'index': i + 1,
            'skill_name': func_name,
            'description': description,
            'parameters': kwargs
        }
        subtasks.append(subtask_info)
    
    return subtasks

# Extract and print subtask descriptions
subtask_descriptions = extract_subtask_descriptions(expert_skill_sequence)
print("\n" + "="*80)
print("EXPERT SKILL SEQUENCE - SUBTASK DESCRIPTIONS")
print("="*80)
for subtask in subtask_descriptions:
    print(f"\nSubtask {subtask['index']}: {subtask['description']}")
    print(f"  Skill: {subtask['skill_name']}")
    if subtask['parameters']:
        print(f"  Parameters: {subtask['parameters']}")
print("\n" + "="*80)
print(f"Total subtasks: {len(subtask_descriptions)}")
print("="*80 + "\n")
