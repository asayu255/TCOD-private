from typing import List

# --------------------- ALFWorld --------------------- #
ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

def parse_action(response):
    try:
        # parse the action within the <action> </action> tag
        action = response.split("<action>")[1].split("</action>")[0].strip()
        return action
    except Exception as e:
        print(f"Error parsing action: {e}, response = {response}")
        return ""

def format_observation(observation: str):
    return observation.strip()


HISTORY_LENGTH = 2
MEMORY_FORMAT = "[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"


def _extract_task(text_obs: str) -> str:
    """Extract the task description from the text observation."""
    task_start = text_obs.find("Your task is to: ")
    if task_start != -1:
        return text_obs[task_start + len("Your task is to: ") :].strip()
    raise ValueError("Task description not found in text observation.")


def _format_history(observation: str, step_num: int, act: str) -> str:
    """Format observation and action for action_history."""
    return MEMORY_FORMAT.format(step_num=step_num, obs=observation.strip(), act=act)


def unwrap_info_value(value):
    """Unwrap textworld.gym per-env list wrapping of info values."""
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def serialize_facts(facts) -> "List[str] | None":
    """Serialize textworld Proposition facts to sorted strings.

    Returns None on any failure so diagnostic logging degrades gracefully
    (L5 then falls back to the description+inventory proxy offline).
    """
    if facts is None:
        return None
    try:
        # textworld.gym may wrap infos in a per-env list
        if isinstance(facts, list) and len(facts) == 1 and isinstance(facts[0], list):
            facts = facts[0]
        serialized = []
        for p in facts:
            if isinstance(p, str):
                serialized.append(p)
            else:
                args = ",".join(getattr(a, "name", str(a)) for a in p.arguments)
                serialized.append(f"{p.name}({args})")
        return sorted(serialized)
    except Exception:
        return None


def _create_alfworld_env(game_file_path: str, request_facts: bool = False):
    """Create AlfWorld textworld environment.

    Args:
        game_file_path: Path to the game file
        request_facts: Also request symbolic facts / won / lost in EnvInfos
            (used by diagnostic logging; default False keeps existing behavior)
    """
    try:
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredExpert,
            AlfredExpertType,
        )

        expert = AlfredExpert(expert_type=AlfredExpertType.HANDCODED)
        if request_facts:
            request_infos = textworld.EnvInfos(
                description=True,
                inventory=True,
                admissible_commands=True,
                facts=True,
                won=True,
                lost=True,
            )
        else:
            request_infos = textworld.EnvInfos(
                description=True, inventory=True, admissible_commands=True
            )
        env_id = textworld.gym.register_game(
            game_file_path, request_infos, wrappers=[AlfredDemangler(), expert]
        )
        return textworld.gym.make(env_id)
    except Exception as e:
        raise ImportError(
            f"Error creating AlfWorld env: {e}. "
            "Ensure alfworld is installed: https://github.com/alfworld/alfworld"
        ) from e


def _create_alfworld_env_with_checkpoint(
    game_file_path: str,
    actions: List[str],
    checkpoint_step: int,
    request_facts: bool = False,
):
    """Create AlfWorld environment and execute actions up to checkpoint_step.

    Args:
        game_file_path: Path to the game file
        actions: List of predefined expert actions
        checkpoint_step: Number of actions to execute before letting model take over
        request_facts: Also request symbolic facts / won / lost in EnvInfos

    Returns:
        tuple: (
            env,
            observation,
            info,
            history,
            task_description,
            current_step,
            done,
            replay_records,  # list of {"observation", "action"} for replayed steps
        )
    """
    env = _create_alfworld_env(game_file_path, request_facts=request_facts)
    observation, info = env.reset()

    task_description = _extract_task(observation)
    history: List[str] = []
    replay_records: List[dict] = []

    # Execute predefined actions up to checkpoint_step
    done = False
    for step in range(min(checkpoint_step, len(actions))):
        action = actions[step]
        format_obs = format_observation(observation)
        history.append(_format_history(format_obs, step + 1, action))
        replay_records.append({"observation": format_obs, "action": action})
        observation, reward, done, info = env.step(action)

        if done:
            # If task completes before checkpoint, return the final state
            break

    return env, observation, info, history, task_description, len(history), done, replay_records

