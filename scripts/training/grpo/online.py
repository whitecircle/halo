#!/usr/bin/env python
"""RLVR online GRPO against a vLLM server, scored by the config's ``rewards`` terms. Modes: EP, TP, ETP (no CP); the
rollout server takes its own GPUs, so size the launch to the remaining ones."""

import json

from datasets import DatasetDict, Features, Value
from trl import GRPOConfig

from halo.config_validation import reject_non_default_args
from halo.configs.grpo import RLRRArguments
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_generation_prompt
from halo.data.conversation import (
    as_conversation,
    chat_template_kwargs,
    fold_system_into_conversation,
    resolve_conversation_feature,
    template_column_kwargs,
)
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import blank_conversation
from halo.data.render_columns import reject_missing_render_column, render_column_checks_across_ranks
from halo.data.sources.paths import TRAIN_TEST_SPLITS
from halo.data.vlm_detection import reject_audio_columns, reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    grpo_row_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    verify_backend_on_rank0,
    with_distributed_teardown,
)
from halo.environments.episodes.reasoning_effort import stable_reasoning_effort
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, VLLM_BACKEND
from halo.model_loading.parallel.frozen_models import (
    load_reference_model_for_on_policy_grpo,
    reject_unfit_on_policy_reference,
)
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.introspection.config_access import config_model_types
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import llama_4_query_scale_start
from halo.rewards.graders.verifiable import RLVR_GRADERS
from halo.rewards.trl_reward_functions import ScorerRewardFunction, build_trl_reward_functions
from halo.runtime.collectives import barrier
from halo.trainers.distillation.sdpg import DistributedSDPGTrainer
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.rollout.engine_preflight import (
    ServerRequirements,
    verify_context_window,
    verify_sampler_logprob_reference,
    verify_server_flags,
)
from halo.trainers.grpo.rollout.weight_push import is_composite_served, reject_unsyncable_config


def build_rlvr_row_fn(args: OnlineGRPOScriptArguments, tokenizer):
    """Row transform: the rendered generation prompt, its conversation and the ground-truth answer. Accepts
    message-list and string prompts."""

    def process_for_rlvr(row):
        prompt_data = as_conversation(row[args.prompt_field])
        answer_data = row.get(args.answer_field)

        if not isinstance(prompt_data, list):
            raise ValueError(f"Invalid prompt format: {type(prompt_data)}")
        # The system prompt leads only a conversation that does not already open with one; an
        # unconditional insert stacks two.
        messages = fold_system_into_conversation(
            list(prompt_data), args.system_prompt, model_supports_system_role=True
        )

        template_kwargs = chat_template_kwargs(row, interleaved_thinking=False, **template_column_kwargs(args))
        # The run-wide steer, refused beside a per-row level. "random" draws from the prompt itself: without a shared
        # filesystem every node maps the rows, and one prompt's generations may span nodes.
        effort = args.reasoning_effort
        if effort == RANDOM_REASONING_EFFORT:
            effort = stable_reasoning_effort(json.dumps(messages))
        if effort is not None:
            template_kwargs["reasoning_effort"] = effort

        formatted_prompt = render_generation_prompt(
            tokenizer, messages, max_prompt_length=args.max_prompt_length, **template_kwargs
        )
        # Over-budget prompts are dropped by their blank prompt; every column keeps its real type, since
        # an all-rejected first writer batch otherwise fixes a null column the real batches cannot cast to.
        if formatted_prompt is None:
            return {"prompt": "", "conversation": blank_conversation(messages), "answer": ""}

        # The scored terms read the conversation itself, not the rendered template the engine takes.
        return {
            "prompt": formatted_prompt,
            "conversation": messages,
            "answer": str(answer_data) if answer_data is not None else "",
        }

    return process_for_rlvr


def rlvr_map_features(args: OnlineGRPOScriptArguments, features: Features) -> Features:
    """The RLVR map's columns over a split typed ``features``, pinned: ``datasets`` would type ``conversation``, a
    column the map adds, from each worker's first rows, so messages that differ in keys, or a key null in all of a
    worker's first rows, give workers types that do not concatenate."""
    conversation = resolve_conversation_feature(features[args.prompt_field], args.system_prompt)
    return Features({"prompt": Value("string"), "conversation": conversation, "answer": Value("string")})


def process_dataset(args: OnlineGRPOScriptArguments, tokenizer, ds):
    """COLLECTIVE: the train and test splits' rows as :func:`build_rlvr_row_fn` renders them, in the columns of
    :func:`rlvr_map_features` alone, the rows over ``max_prompt_length`` dropped. A split the run does not read is
    left out: it may lack the prompt column."""
    process_for_rlvr = build_rlvr_row_fn(args, tokenizer)
    processed = {}
    for name in TRAIN_TEST_SPLITS:
        if name not in ds:
            continue
        split = ds[name]
        features = rlvr_map_features(args, split.features)
        # Split by split: the pinned schema names every output column, at the type its own split's prompt holds.
        processed[name] = coordinated_map_and_filter(
            DatasetDict({name: split}),
            process_for_rlvr,
            filter_field="prompt",
            num_proc=resolve_map_num_proc(args.dataset_num_proc),
            remove_columns=[column for column in split.column_names if column not in features],
            desc="Processing dataset for RLVR Online GRPO",
            cache_key_extras={
                "system_prompt": args.system_prompt,
                **template_column_kwargs(args),
                "prompt_field": args.prompt_field,
                "answer_field": args.answer_field,
                "max_prompt_length": args.max_prompt_length,
                # Steers the prompt at map time, and the closure holding it is a dataclass the cache
                # fingerprint skips, so a changed effort would otherwise reuse the old rendering.
                "reasoning_effort": args.reasoning_effort,
            },
            features=features,
        )[name]
    return DatasetDict(processed)


def main():
    args, grpo_config, model_config, dist_args = parse_script_args(
        OnlineGRPOScriptArguments, GRPOConfig, ModelArguments, ParallelismArguments
    )

    # Each block's tunables reach the trainer only through its gate, so a value set beside a closed
    # gate is inert (its defaults are truthy, hence the default-comparing form).
    if not args.use_rlrr:
        reject_non_default_args("RLVR Online GRPO with use_rlrr off", args, *RLRRArguments.TUNABLES)
    if not args.use_sdpg:
        reject_non_default_args("RLVR Online GRPO with use_sdpg off", args, *args.SDPG_TUNABLES)

    # --use_sdpg swaps in the SDPG trainer over the same rollout and verifier machinery; class and OPD kwargs differ.
    trainer_cls = DistributedSDPGTrainer if args.use_sdpg else DistributedOnlineGRPOTrainer
    context = init_training_script(
        args,
        grpo_config,
        model_config,
        dist_args,
        script_prefix="rlvr-online-grpo",
        trainer_cls=trainer_cls,
        row_sources=(args,),
    )
    parallelism_config = context.parallelism_config

    # The family's verdict, before the datasets, the load and the server preflights it would pay for first.
    checkpoint_config, _ = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    reject_unsyncable_config(
        checkpoint_config,
        VLLM_BACKEND,
        args.rollout_weight_precision,
        text_only_model=args.text_only_model,
        validated_composite_push=trainer_cls.VALIDATED_COMPOSITE_PUSH,
    )

    # The trainer gets dataset_presharded so it does not re-shard. The prompt column is the loader's render column: it
    # must exist, and empty-prompt rows drop.
    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.prompt_field,
        conversation_knob="prompt_field",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "RLVR Online GRPO")
        reject_audio_columns(ds, "RLVR Online GRPO")
        # Read with .get, so a mistyped answer_field would yield empty answers: all-zero verifiable rewards, a judge
        # shown an empty reference, an SDPG hint with no answer. A run none of whose terms reads the answer (a reward
        # model, White Circle, a judge with include_reference off) needs no answer column.
        hints_answer = args.use_sdpg and args.sdpg_beta_base != 0.0
        if args.answer_field and (hints_answer or any(term.reads_answer for term in args.reward_terms)):
            reject_missing_render_column(ds, str(args.dataset), "answer_field", args.answer_field)

    # Prompts and completions are collated into padded batches.
    requested_attn = grpo_row_attn_implementation(
        model_config,
        grpo_config,
        packed_microbatches=args.packed_microbatch_tokens is not None,
        sinks_reset=args.reset_sinks,
        checkpoint_config=checkpoint_config,
    )
    reject_unfit_on_policy_reference(model_config, grpo_config, parallelism_config)
    model, tokenizer = load_model_and_tokenizer(context, grpo_config, model_config, args, attn_default=requested_attn)

    # max_completion_length is the generation budget here (TRL passes it to vLLM), so it is an explicit
    # hyperparameter; max_prompt_length is a dataset filter (rows over it are dropped, not truncated).
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=grpo_config.max_completion_length,
        completion_budget_required=True,
    )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)

    processed_ds = process_dataset(args, tokenizer, ds)

    train_dataset = processed_ds["train"]
    eval_dataset = processed_ds.get("test", None)

    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, grpo_config)

    # One TRL reward function per configured term, weighted by the term; process_for_rlvr keeps the
    # conversation a scorer reads and renders the ground truth into "answer", a judge's reference.
    reward_funcs, reward_weights = build_trl_reward_functions(
        args.reward_terms, RLVR_GRADERS, prompt_column="conversation", reference_column="answer"
    )
    # A judge or reward-model term is probed before the trainer exists: a bad URL, key or model would
    # otherwise score every row None and train on nothing.
    for function in reward_funcs:
        if isinstance(function, ScorerRewardFunction):
            verify_backend_on_rank0(function.scorer.verify, f"reward term {function.term.name!r}")

    # TRL's generation client's base-URL precedence (a set vllm_server_base_url wins over host:port),
    # so the probe hits the server the trainer will actually generate against.
    vllm_base_url = (
        grpo_config.vllm_server_base_url
        if grpo_config.vllm_server_base_url is not None
        else f"http://{grpo_config.vllm_server_host}:{grpo_config.vllm_server_port}"
    )
    verify_context_window(
        [vllm_base_url],
        single_turn_tokens=(args.max_prompt_length or 0) + grpo_config.max_completion_length,
        backend=VLLM_BACKEND,
        connection_timeout=grpo_config.vllm_server_timeout,
    )
    verify_server_flags(
        [vllm_base_url],
        ServerRequirements(
            is_moe=has_routed_experts(model.config),
            weight_precision=args.rollout_weight_precision,
            model_types=config_model_types(model.config),
            llama_4_scale_start=llama_4_query_scale_start(model.config),
            composite_served=is_composite_served(model.config, VLLM_BACKEND),
        ),
        backend=VLLM_BACKEND,
        connection_timeout=grpo_config.vllm_server_timeout,
    )
    # TRL's IS correction divides by the engine's logprobs too: they must carry the sampling temperature,
    # and a sequence-level IS mode sums the per-token log-ratios, which a reference renormalized over the
    # sampler's cut drives toward a zero sequence weight. TRL's unset min_p (None) samples with no cut.
    verify_sampler_logprob_reference(
        [vllm_base_url],
        temperature=grpo_config.temperature,
        top_p=grpo_config.top_p,
        top_k=grpo_config.top_k,
        min_p=0.0 if grpo_config.min_p is None else grpo_config.min_p,
        repetition_penalty=grpo_config.repetition_penalty,
        sequence_ratio_active=DistributedOnlineGRPOTrainer.sums_sequence_logratio(grpo_config),
        backend=VLLM_BACKEND,
        connection_timeout=grpo_config.vllm_server_timeout,
    )
    # The KL reference TRL would otherwise build; None where the run holds none. After the server preflights, so a
    # misconfigured server fails before a second model load.
    ref_model = load_reference_model_for_on_policy_grpo(
        args,
        model_config,
        grpo_config,
        parallelism_config,
        tokenizer,
        peft_config=peft_config,
        reset_sinks=args.reset_sinks,
        attn_default=requested_attn,
    )

    grpo_config.reward_weights = reward_weights

    barrier()

    callbacks = configure_balancing_and_build_callbacks(args, grpo_config, model, context)
    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = trainer_cls(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        rlrr_config=args.build_rlrr_config(),
        drop_degenerate_groups=args.drop_degenerate_groups,
        scale_rewards_std_floor=args.scale_rewards_std_floor,
        use_maxrl=args.use_maxrl,
        balance_token_mass=args.balance_token_mass,
        early_stop=args.build_early_stop_config(),
        use_chunked_grpo_logprobs=args.use_chunked_grpo_logprobs,
        log_phase_times=args.log_phase_times,
        packed_microbatch_tokens=args.packed_microbatch_tokens,
        rollout_weight_precision=args.rollout_weight_precision,
        balance_rank_tokens=args.balance_rank_tokens,
        loss_forward_importance_weights=args.loss_forward_importance_weights,
        save_completions=args.save_completions,
        **args.build_sdpg_kwargs(),
    )
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name="RLVR Online GRPO",
        extra_start_log=[
            f"Reward functions: {[f.__name__ for f in reward_funcs]}",
            f"Reward weights: {reward_weights}",
        ],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
