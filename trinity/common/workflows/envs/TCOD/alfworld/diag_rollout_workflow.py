# -*- coding: utf-8 -*-
"""Diagnostic rollout-collection workflow for AlfWorld (OMAD phase-1).

Lets the *rollout model itself* act in the environment and logs trajectories
with the diagnostic schema. Used to collect teacher-occupancy samples
(point ``model.model_path`` at the teacher in a ``mode: explore`` config)
and student-init reference rollouts (point it at the base student).

Differences from the OPD workflow:
- No auxiliary (teacher) model is required. If one IS configured, per-turn
  KL against it is computed exactly like OPD; otherwise ``kl_sum`` is null
  and ``teacher_logprobs`` is set to the policy's own logprobs so that the
  explore-mode experience pipeline's ``multi_turn_opd`` advantage operator
  computes zero advantages instead of crashing.
- ``diag_log_dir`` is mandatory (collection without logging is pointless).
"""

from dataclasses import asdict
from typing import List, Optional

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.workflows import WORKFLOWS, Task, Workflow

from trinity.common.workflows.envs.TCOD.alfworld.utils import (
    ALFWORLD_TEMPLATE_NO_HIS,
    ALFWORLD_TEMPLATE,
    HISTORY_LENGTH,
    parse_action,
    format_observation,
    serialize_facts,
    unwrap_info_value,
    _extract_task,
    _format_history,
    _create_alfworld_env,
)
from trinity.diagnostics.logger import EpisodeDiagAccumulator


@WORKFLOWS.register_module("Diag_rollout_alfworld_workflow")
class DiagRolloutAlfworldWorkflow(Workflow):
    """Rollout-collection workflow with diagnostic logging for AlfWorld."""

    is_async: bool = True
    can_reset: bool = True
    can_repeat: bool = False

    def __init__(
        self,
        *,
        task: Task,
        model: ModelWrapper,
        auxiliary_models: Optional[List[ModelWrapper]] = None,
    ):
        super().__init__(
            task=task,
            model=model,
            auxiliary_models=auxiliary_models,
        )
        self.reset(task)

        # Optional: if a teacher auxiliary model is configured, log per-turn KL
        self.teacher_model = None
        if self.auxiliary_model_wrappers:
            self.teacher_model = self.auxiliary_model_wrappers[0]

        self.temperature = task.workflow_args.get("temperature", 1.0)
        self.max_env_steps = task.workflow_args.get("max_env_steps", 30)
        self.is_eval = task.is_eval

        self.diag_log_dir = task.workflow_args.get("diag_log_dir")
        assert self.diag_log_dir, (
            "Diag_rollout_alfworld_workflow requires workflow_args.diag_log_dir"
        )
        self.diag_log_facts = task.workflow_args.get("diag_log_facts", True)
        self.diag_log_prompts = task.workflow_args.get("diag_log_prompts", True)
        self.diag_policy_tag = task.workflow_args.get("diag_policy_tag", "teacher")

    def reset(self, task: Task):
        """Reset the workflow with a new task."""
        self.task = task
        self.format_args = task.format_args
        self.raw_task = task.raw_task
        self.task_desc = task.task_desc or "0"
        self.is_eval = task.is_eval

    def set_repeat_times(self, repeat_times, run_id_base):
        self.repeat_times = repeat_times
        self.task.rollout_args.n = repeat_times
        self.run_id_base = run_id_base

    def compute_reward(self, response: Experience) -> float:
        return getattr(self, "_final_reward", 0.0)

    @property
    def rollout_args(self):
        return asdict(self.task.rollout_args)

    def format_messages(self):
        return []

    async def run_async(self) -> List[Experience]:
        game_file_path = self.task_desc
        env = _create_alfworld_env(game_file_path, request_facts=self.diag_log_facts)
        try:
            return await self._run_episode(env)
        finally:
            env.close()

    async def _run_episode(self, env) -> List[Experience]:
        observation, info = env.reset()
        self._env_done = False
        self._env_rounds = 0

        task_description = _extract_task(observation)
        history: List[str] = []
        memory = self.format_messages()
        turn_responses: List[Experience] = []

        diag_acc = EpisodeDiagAccumulator(
            self.diag_log_dir,
            policy_tag=self.diag_policy_tag,
            workflow="diag_rollout",
            batch_id=getattr(self.task, "batch_id", None),
            is_eval=self.is_eval,
            game_file=self.task_desc,
            max_env_steps=self.max_env_steps,
            temperature=self.temperature,
            checkpoint_step=0,
        )

        kwargs = {**self.rollout_args, "n": 1}
        if kwargs.get("logprobs") is None:
            kwargs["logprobs"] = 0

        for r in range(self.max_env_steps):
            format_obs = format_observation(observation)
            admissible_commands = info.get("admissible_commands", [])
            if admissible_commands and isinstance(admissible_commands[0], list):
                admissible_commands = admissible_commands[0]
            reformatted_admissible = "\n ".join(
                f"'{s}'" for s in admissible_commands if s != "help"
            )

            if len(history) < HISTORY_LENGTH:
                user_content = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=format_obs,
                    admissible_actions=reformatted_admissible,
                )
            else:
                action_history_str = "\n".join(
                    history[-HISTORY_LENGTH:]
                    if len(history) >= HISTORY_LENGTH
                    else history
                )
                user_content = ALFWORLD_TEMPLATE.format(
                    task_description=task_description,
                    step_count=r,
                    history_length=min(HISTORY_LENGTH, len(history)),
                    action_history=action_history_str,
                    current_step=r + 1,
                    current_observation=format_obs,
                    admissible_actions=reformatted_admissible,
                )

            memory = memory + [{"role": "user", "content": user_content}]

            responses = await self.model.chat_async(memory, **kwargs)
            response = responses[0]
            response_text = response.response_text or ""
            memory.append({"role": "assistant", "content": response_text})

            if response.logprobs is None:
                raise RuntimeError(
                    "DiagRolloutAlfworldWorkflow requires the rollout model to return "
                    "logprobs. Set rollout_args.logprobs (e.g. 0) in task config."
                )
            turn_responses.append(response)

            action = parse_action(response_text)
            history.append(_format_history(format_obs, r + 1, action))
            diag_facts = (
                serialize_facts(info.get("facts")) if self.diag_log_facts else None
            )
            observation, reward, done, info = env.step(action)
            diag_acc.record_turn(
                turn_index=r,
                observation=format_obs,
                admissible_commands=admissible_commands,
                response_text=response_text,
                action_raw=action,
                next_observation=format_observation(str(observation)),
                facts=diag_facts,
                user_content=user_content if self.diag_log_prompts else None,
                response_token_count=len(response.logprobs),
            )
            if done:
                self._env_done = True
                self._env_rounds = r + 1
                self._final_reward = 1.0
                break
        else:
            self._env_rounds = self.max_env_steps
            self._final_reward = 0.0

        per_turn_kl_sums: List[float] = []
        for i, response in enumerate(turn_responses):
            student_resp_logprobs = response.logprobs
            if self.teacher_model is not None:
                teacher_logprobs = await self.teacher_model.logprobs_async(
                    tokens=response.tokens.tolist(),
                    temperature=self.temperature,
                )
                resp_start = response.prompt_length - 1
                teacher_resp_logprobs = teacher_logprobs[resp_start:]
                assert len(teacher_resp_logprobs) == len(student_resp_logprobs), (
                    f"Length mismatch: teacher_logprobs={len(teacher_resp_logprobs)}, "
                    f"policy_logprobs={len(student_resp_logprobs)}."
                )
                response.teacher_logprobs = teacher_resp_logprobs
                kl_sum = (student_resp_logprobs - teacher_resp_logprobs).sum().item()
                per_turn_kl_sums.append(kl_sum)
                diag_acc.set_turn_kl(i, kl_sum, len(student_resp_logprobs))
            else:
                # Keep the explore-mode experience pipeline (multi_turn_opd
                # advantage operator) from crashing: zero advantage everywhere.
                # kl_sum stays null in the diagnostic record.
                response.teacher_logprobs = student_resp_logprobs

            if response.metrics is None:
                response.metrics = {}
            response.reward = self.compute_reward(response)
            response.eid.run = getattr(self, "run_id_base", 0)
            response.eid.step = i
            if self.teacher_model is not None:
                response.metrics["turn_kl_sum"] = per_turn_kl_sums[-1]
                response.metrics["turn_response_tokens"] = float(len(student_resp_logprobs))

        if turn_responses:
            last_response = turn_responses[-1]
            if last_response.metrics is None:
                last_response.metrics = {}
            last_response.metrics["env_rounds"] = self._env_rounds
            last_response.metrics["env_done"] = 1.0 if self._env_done else 0.0
            if per_turn_kl_sums:
                last_response.metrics["kl_divergence"] = sum(per_turn_kl_sums)

        diag_acc.finalize(
            final_reward=getattr(self, "_final_reward", 0.0),
            env_done=self._env_done,
            env_rounds=self._env_rounds,
            won=unwrap_info_value(info.get("won")),
            lost=unwrap_info_value(info.get("lost")),
        )

        return turn_responses
