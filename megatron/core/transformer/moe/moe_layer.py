# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Protocol, Union

import torch

from megatron.core import parallel_state, tensor_parallel, utils
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_utils import (
    MoECudaGraphPartialCaptureSignal,
    MoECudaGraphTensorStore,
    get_default_pg_collection,
    maybe_skip_or_early_return_by_cudagraph,
)
from megatron.core.transformer.moe.expert_replica_routing import (
    ExpertGPUPlanner,
    ExpertReplicaSynchronizer,
    build_expert_replica_layout,
)
from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAllGatherTokenDispatcher,
    MoEAlltoAllTokenDispatcher,
    MoEFlexTokenDispatcher,
    MoETokenDispatcher,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import internal_api

try:
    import transformer_engine as te  # pylint: disable=unused-import

    from megatron.core.extensions.transformer_engine import TELinear, te_checkpoint

    HAVE_TE = True
except ImportError:
    HAVE_TE = False


logger = logging.getLogger(__name__)


DD_PLANNER_SUMMARY = {}


class RouterInterface(Protocol):
    """Interface for the router used in an MoELayer."""

    def forward(self, input: torch.Tensor, /) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the router.

        Returns:
            A tuple of (probabilities, routing_map).
        """
        ...

    def set_layer_number(self, layer_number: int) -> None:
        """Set the layer number for the router.

        Called from transformer_layer during initialization.
        """
        ...


class RouterBuilder(Protocol):
    """Protocol for building a Router."""

    def __call__(
        self, /, *, config: TransformerConfig, pg_collection: ProcessGroupCollection | None
    ) -> RouterInterface: ...


@dataclass
class MoESubmodules:
    """MoE Layer Submodule spec"""

    experts: Union[ModuleSpec, type] = None
    shared_experts: Union[ModuleSpec, type] = None
    router: RouterBuilder = TopKRouter


class BaseMoELayer(MegatronModule, ABC):
    """Base class for a mixture of experts layer.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        super(BaseMoELayer, self).__init__(config)
        self.config = config
        self.layer_number = layer_number
        self.ep_group = pg_collection.ep
        # use pg_collection.expt_tp_group as tensor parallel group in this module.
        self.attn_tp_group = pg_collection.tp
        ep_size = utils.get_pg_size(self.ep_group)
        ep_rank = utils.get_pg_rank(self.ep_group)
        assert ep_size > 0, "Expected non-negative expert parallel size"

        # DD: keep the original static expert placement for reference.
        # assert self.config.num_moe_experts % ep_size == 0
        # self.num_local_experts = self.config.num_moe_experts // ep_size
        # local_expert_indices_offset = ep_rank * self.num_local_experts
        #
        # self.use_shared_expert = self.config.moe_shared_expert_intermediate_size is not None
        # self.shared_expert_overlap = self.config.moe_shared_expert_overlap
        #
        # self.local_expert_indices = [
        #     local_expert_indices_offset + i for i in range(self.num_local_experts)
        # ]
        # assert all(map(lambda x: x < self.config.num_moe_experts, self.local_expert_indices))
        # DD
        self.use_shared_expert = self.config.moe_shared_expert_intermediate_size is not None
        self.shared_expert_overlap = self.config.moe_shared_expert_overlap
        assert not (
            self.config.expert_replication_factor > 1 and not self.config.enable_gpu_router
        ), "DD expert replication currently requires enable_gpu_router to be enabled."
        self.expert_replica_layout = build_expert_replica_layout(
            self.config.num_moe_experts,
            ep_size,
            self.config.expert_replication_factor,
        )
        self.num_local_experts = self.expert_replica_layout.num_local_experts
        self.local_expert_indices = self.expert_replica_layout.rank_to_logical[ep_rank]
        self.gpu_planner = None
        self.expert_replica_synchronizer = None
        if self.config.enable_gpu_router and self.config.expert_replication_factor > 1:
            assert utils.get_pg_size(pg_collection.pp) == 1, (
                "DD expert replica correctness currently requires pipeline parallel size 1"
            )
            assert utils.get_pg_size(pg_collection.expt_tp) == 1, (
                "DD expert replica correctness currently requires expert tensor parallel size 1"
            )
            self.gpu_planner = ExpertGPUPlanner(
                self.expert_replica_layout,
                mode=self.config.gpu_router_mode,
                dispatch_alpha=self.config.dispatch_alpha,
                dispatch_beta=self.config.dispatch_beta,
                comp_coeff=self.config.comp_coeff,
            )
        # DD
        self.router: RouterInterface = None
        self.experts = None
        self.shared_experts = None
        self.token_dispatcher: Optional[MoETokenDispatcher] = None
        self.layer_number = layer_number

    @abstractmethod
    def forward(self, hidden_states):
        """Forward method for the MoE layer."""
        pass

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the MoE layer."""
        self.layer_number = layer_number
        self.router.set_layer_number(layer_number)


class MoELayer(BaseMoELayer):
    """Mixture of Experts layer.

    This layer implements a Mixture of Experts model, where each token is routed to a
    subset of experts. This implementation supports different token dispatching
    strategies such as All-to-All and All-Gather.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: Optional[MoESubmodules] = None,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        self.submodules = submodules
        # TODO(Hepteract): delete the usage of the global parallel_state.
        # Initialize process groups with the global parallel_state.
        if pg_collection is None:
            pg_collection = get_default_pg_collection()
        super(MoELayer, self).__init__(
            config=config, layer_number=layer_number, pg_collection=pg_collection
        )
        # If using mcore cudagraphs, recompute is handled by transformer_layer.MoETransformerLayer
        self.moe_layer_recompute = (
            config.recompute_granularity == 'selective'
            and "moe" in config.recompute_modules
            and config.cuda_graph_impl != 'local'
        )
        self.shared_experts_recompute = (
            config.recompute_granularity == 'selective'
            and "shared_experts" in config.recompute_modules
        )

        self.tp_group = pg_collection.tp

        # Initialize router.
        self.router = submodules.router(config=self.config, pg_collection=pg_collection)
        self.tp_group = pg_collection.tp

        # Initialize latent projections.
        if self.config.moe_latent_size:
            assert HAVE_TE, "TransformerEngine is required for MoE latent projections."
            self.fc1_latent_proj = TELinear(
                self.config.hidden_size,
                self.config.moe_latent_size,
                parallel_mode="duplicated",
                config=self.config,
                init_method=self.config.init_method,
                bias=self.config.add_bias_linear,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                is_expert=False,
            )
            self.fc2_latent_proj = TELinear(
                self.config.moe_latent_size,
                self.config.hidden_size,
                parallel_mode="duplicated",
                config=self.config,
                init_method=self.config.output_layer_init_method,
                bias=self.config.add_bias_linear,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                is_expert=False,
            )

        # Initialize token dispatcher
        if config.moe_token_dispatcher_type == "allgather":
            self.token_dispatcher = MoEAllGatherTokenDispatcher(
                self.num_local_experts,
                self.local_expert_indices,
                config=self.config,
                pg_collection=pg_collection,
            )
        elif config.moe_token_dispatcher_type == "alltoall":
            self.token_dispatcher = MoEAlltoAllTokenDispatcher(
                self.num_local_experts,
                self.local_expert_indices,
                config=self.config,
                pg_collection=pg_collection,
            )
        elif config.moe_token_dispatcher_type == "flex":
            self.token_dispatcher = MoEFlexTokenDispatcher(
                self.num_local_experts,
                self.local_expert_indices,
                config=self.config,
                pg_collection=pg_collection,
            )
        else:
            raise ValueError(
                f"Unsupported token dispatcher type: {config.moe_token_dispatcher_type}"
            )

        # DD: override dispatcher expert metadata when logical expert replicas are enabled.
        self.token_dispatcher.num_experts = self.expert_replica_layout.logical_num_experts

        # Initialize experts
        self.experts = build_module(
            self.submodules.experts,
            self.num_local_experts,
            self.config,
            pg_collection=pg_collection,
        )
        # DD: keep logical replicas semantically equivalent to their base expert.
        if self.config.expert_replication_factor > 1:
            self.expert_replica_synchronizer = ExpertReplicaSynchronizer(
                self.expert_replica_layout, self.ep_group, self.local_expert_indices
            )
            if isinstance(self.experts, GroupedMLP):
                assert self.experts.weight1.is_cuda and self.experts.weight2.is_cuda, (
                    "DD expert replica synchronization requires GPU expert parameters"
                )
                self.expert_replica_synchronizer.sync_initial_parameters(self.experts)
            elif isinstance(self.experts, TEGroupedMLP):
                self.expert_replica_synchronizer.sync_te_grouped_initial_parameters(
                    self.experts
                )
            elif isinstance(self.experts, SequentialMLP):
                self.expert_replica_synchronizer.sync_sequential_initial_parameters(
                    self.experts.local_experts
                )
            else:
                raise AssertionError(
                    "DD expert replica correctness currently supports GroupedMLP, TEGroupedMLP, or SequentialMLP"
                )
            self.register_load_state_dict_post_hook(self._sync_expert_replicas_after_load)
        # DD

        # Initialize shared experts
        if self.use_shared_expert:
            self.shared_experts = build_module(
                self.submodules.shared_experts,
                config=self.config,
                pg_collection=pg_collection,
                gate=self.config.moe_shared_expert_gate,
            )
            if self.shared_expert_overlap:
                self.token_dispatcher.set_shared_experts(self.shared_experts)

        # Cudagraph tensor store for resuming the forward pass from the end of the cudagraph.
        self.cudagraph_tensor_store = MoECudaGraphTensorStore()
        self.fwd_execution_map = ["route", "expert_compute", "postprocess"]

    @maybe_skip_or_early_return_by_cudagraph("route")
    def route(self, hidden_states: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """Compute token routing for preprocessing.

        This method uses the router to determine which experts to send each token to,
        producing routing probabilities and a mapping.
        """
        probs, routing_map = apply_module(self.router)(hidden_states, padding_mask)
        return probs, routing_map

    @maybe_skip_or_early_return_by_cudagraph("preprocess")
    def preprocess(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ):
        """Preprocess token routing for dispatch.

        This method preprocesses the hidden states and routing probabilities for the token
        dispatcher.
        """
        # DD: keep the original preprocess logic for reference.
        # if self.config.moe_latent_size:
        #     assert (
        #         not self.shared_expert_overlap
        #     ), "Shared expert overlap not supported when MoE latent projections are used."
        #     hidden_states, _ = self.fc1_latent_proj(hidden_states)
        # hidden_states, probs = self.token_dispatcher.dispatch_preprocess(
        #     hidden_states, routing_map, probs
        # )
        # DD
        if self.config.moe_latent_size:
            assert (
                not self.shared_expert_overlap
            ), "Shared expert overlap not supported when MoE latent projections are used."
            hidden_states, _ = self.fc1_latent_proj(hidden_states)
        if self.gpu_planner is not None:
            owner_rank = utils.get_pg_rank(self.ep_group)
            log_interval = self.config.gpu_router_log_interval if self.config.gpu_router_mode != "none" else 0
            probs, routing_map, planner_stats = self.gpu_planner.remap(
                probs,
                routing_map,
                owner_rank=owner_rank,
                ep_size=utils.get_pg_size(self.ep_group),
                logical_num_local_experts=self.num_local_experts,
                hidden_shape=hidden_states.shape,
                hidden_dtype_size=hidden_states.element_size(),
                log_interval=log_interval,
            )
            # Skip detailed logging for "none" mode to reduce overhead
            if self.config.gpu_router_mode != "none":
                summary = DD_PLANNER_SUMMARY.setdefault(
                    self.layer_number,
                    {
                        "calls": 0,
                        "baseline_comm": 0.0,
                        "planned_comm": 0.0,
                        "baseline_load": 0.0,
                        "planned_load": 0.0,
                    },
                )
                summary["calls"] += 1
                summary["baseline_comm"] += planner_stats.baseline_comm_proxy
                summary["planned_comm"] += planner_stats.planned_comm_proxy
                summary["baseline_load"] += planner_stats.baseline_load_proxy
                summary["planned_load"] += planner_stats.planned_load_proxy
                log_interval = self.config.gpu_router_log_interval
                should_log = (
                    log_interval > 0
                    and torch.distributed.get_rank() == 0
                    and summary["calls"] % log_interval == 0
                )
                if should_log:
                    nonzero_logical_loads = [
                        (idx, load)
                        for idx, load in enumerate(planner_stats.planned_logical_expert_loads)
                        if load > 0
                    ]
                    logger.info(
                        "DD mode=%s layer=%s owner_ep_rank=%s tokens=%s assignments=%s baseline_distinct=%.3f planned_distinct=%.3f baseline_comm=%.3f planned_comm=%.3f baseline_msg=%.3f planned_msg=%.3f baseline_vol=%.3f planned_vol=%.3f baseline_max_load=%s planned_max_load=%s baseline_loads=%s planned_loads=%s",
                        self.config.gpu_router_mode,
                        self.layer_number,
                        planner_stats.owner_rank,
                        planner_stats.num_tokens,
                        planner_stats.num_assignments,
                        planner_stats.baseline_distinct_ranks_per_token,
                        planner_stats.planned_distinct_ranks_per_token,
                        planner_stats.baseline_comm_proxy,
                        planner_stats.planned_comm_proxy,
                        planner_stats.baseline_message_proxy,
                        planner_stats.planned_message_proxy,
                        planner_stats.baseline_volume_proxy,
                        planner_stats.planned_volume_proxy,
                        planner_stats.baseline_load_proxy,
                        planner_stats.planned_load_proxy,
                        planner_stats.baseline_rank_loads,
                        planner_stats.planned_rank_loads,
                    )
                    logger.info(
                        "DD mode=%s layer=%s planned_logical_expert_loads=%s",
                        self.config.gpu_router_mode,
                        self.layer_number,
                        nonzero_logical_loads,
                    )
                    avg_baseline_comm = summary["baseline_comm"] / summary["calls"]
                    avg_planned_comm = summary["planned_comm"] / summary["calls"]
                    avg_baseline_load = summary["baseline_load"] / summary["calls"]
                    avg_planned_load = summary["planned_load"] / summary["calls"]
                    logger.info(
                        "DD summary mode=%s layer=%s calls=%s avg_baseline_comm=%.3f avg_planned_comm=%.3f avg_baseline_load=%.3f avg_planned_load=%.3f",
                        self.config.gpu_router_mode,
                        self.layer_number,
                        summary["calls"],
                        avg_baseline_comm,
                        avg_planned_comm,
                        avg_baseline_load,
                        avg_planned_load,
                    )
        hidden_states, probs = self.token_dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs
        )
        # DD
        return hidden_states, probs

    def dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Dispatches tokens to assigned expert ranks via communication.

        This method performs the actual communication (e.g., All-to-All) to distribute
        tokens and their associated probabilities to the devices hosting their assigned
        experts.
        """
        return self.token_dispatcher.token_dispatch(hidden_states, probs)

    # DD: called after backward and DP grad sync, before optimizer step.
    def sync_expert_replica_gradients(self):
        if self.expert_replica_synchronizer is None:
            return
        if isinstance(self.experts, GroupedMLP):
            self.expert_replica_synchronizer.sync_grouped_gradients(self.experts)
        elif isinstance(self.experts, TEGroupedMLP):
            self.expert_replica_synchronizer.sync_te_grouped_gradients(self.experts)
        elif isinstance(self.experts, SequentialMLP):
            self.expert_replica_synchronizer.sync_sequential_gradients(
                self.experts.local_experts
            )

    # DD: called after optimizer.step so the next forward always sees identical replicas.
    @torch.no_grad()
    def sync_expert_replica_parameters(self):
        if self.expert_replica_synchronizer is None:
            return
        if isinstance(self.experts, GroupedMLP):
            self.expert_replica_synchronizer.sync_initial_parameters(self.experts)
        elif isinstance(self.experts, TEGroupedMLP):
            self.expert_replica_synchronizer.sync_te_grouped_initial_parameters(
                self.experts
            )
        elif isinstance(self.experts, SequentialMLP):
            self.expert_replica_synchronizer.sync_sequential_initial_parameters(
                self.experts.local_experts
            )

    @torch.no_grad()
    def _sync_expert_replicas_after_load(self, module, incompatible_keys):
        if self.expert_replica_synchronizer is None:
            return
        if isinstance(self.experts, GroupedMLP):
            self.expert_replica_synchronizer.sync_initial_parameters(self.experts)
        elif isinstance(self.experts, TEGroupedMLP):
            self.expert_replica_synchronizer.sync_te_grouped_initial_parameters(
                self.experts
            )
        elif isinstance(self.experts, SequentialMLP):
            self.expert_replica_synchronizer.sync_sequential_initial_parameters(
                self.experts.local_experts
            )
    # DD

    @maybe_skip_or_early_return_by_cudagraph("shared_experts_compute")
    def shared_experts_compute(self, hidden_states: torch.Tensor):
        """Computes the output of the shared experts.

        If a shared expert is configured and not overlapped with communication,
        it is computed here.
        """
        shared_expert_output = None
        if self.use_shared_expert and not self.shared_expert_overlap:
            # Compute the shared expert separately when not overlapped with communication.
            if self.shared_experts_recompute:
                if self.config.fp8 or self.config.fp4:
                    shared_expert_output = te_checkpoint(
                        self.shared_experts,
                        False,
                        tensor_parallel.random.get_cuda_rng_tracker,
                        parallel_state.get_tensor_model_parallel_group(),
                        hidden_states,
                    )
                else:
                    shared_expert_output = tensor_parallel.checkpoint(
                        self.shared_experts, False, hidden_states
                    )
            else:
                shared_expert_output = self.shared_experts(hidden_states)

        return shared_expert_output

    @internal_api
    def routed_experts_compute(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Computes the output of the routed experts on the dispatched tokens.

        This method first post-processes the dispatched input to get permuted tokens
        for each expert. It then passes the tokens through the local experts.
        The output from the experts is preprocessed for the combine step.
        """
        dispatched_input, tokens_per_expert, permuted_probs = (
            self.token_dispatcher.dispatch_postprocess(hidden_states, probs)
        )
        expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert, permuted_probs)
        assert mlp_bias is None, f"mlp_bias is not supported for {type(self.token_dispatcher)}"
        output = self.token_dispatcher.combine_preprocess(expert_output)

        return output, mlp_bias

    def combine(self, output: torch.Tensor):
        """Combines expert outputs via communication and adds shared expert output.

        This method uses the token dispatcher to combine the outputs from different
        experts (e.g., via an All-to-All communication).
        """
        output = self.token_dispatcher.token_combine(output)
        return output

    def postprocess(self, output: torch.Tensor, shared_expert_output: Optional[torch.Tensor]):
        """Project the output back from latent dimension to hidden dimension after combine
        in latent dimension if needed. Combine expert output with shared_experts if needed."""

        output = self.token_dispatcher.combine_postprocess(output)
        if self.config.moe_latent_size:
            output, _ = self.fc2_latent_proj(output)

        if shared_expert_output is not None:
            output = output + shared_expert_output
        return output

    def router_and_preprocess(self, hidden_states: torch.Tensor):
        """This method is a combined method of route and preprocess. Deprecated."""

        probs, routing_map = self.route(hidden_states)
        hidden_states, probs, residual = self.preprocess(hidden_states, probs, routing_map)
        return hidden_states, probs, residual

    def forward(
        self,
        hidden_states: torch.Tensor,
        intermediate_tensors=None,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        """Forward pass for the MoE layer.

        The forward pass comprises four main steps:
        1. Routing & Preprocessing: Route tokens to the assigned experts and prepare for dispatch.
        2. Dispatch: Tokens are sent to the expert devices using communication collectives.
        3. Expert Computation: Experts process the dispatched tokens.
        4. Combine: The outputs from the experts are combined and returned.

        Args:
            hidden_states (torch.Tensor): The input tensor shape [seq_length, bsz, hidden_size].
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape [seq_length, bsz]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.
        Returns:
            A tuple containing the output tensor and the MLP bias, if any.
        """
        if self.training and self.attn_tp_group.size() > 1 and not self.config.sequence_parallel:
            raise ValueError(
                "During training, performance may degrade if MoE and tensor parallelism"
                "are enabled without also enabling sequence parallelism."
            )
        # Transpose from [bsz, seq_length] to [seq_length, bsz] to align with hidden_states
        if padding_mask is not None:
            padding_mask = padding_mask.transpose(0, 1).bool()

        # MoE forward: route -> dispatch -> compute -> combine
        def custom_forward(hidden_states, intermediate_tensors=None, padding_mask=None):
            profile_interval = self.config.gpu_router_log_interval
            profile_moe = (
                self.gpu_planner is not None
                and profile_interval > 0
                and (self.gpu_planner._call_count + 1) % profile_interval == 0
            )
            profile_rank0 = profile_moe and torch.distributed.get_rank() == 0
            profile_times = {}

            def _profile_start():
                if profile_moe:
                    torch.cuda.synchronize()
                    return time.perf_counter()
                return None

            def _profile_end(name, start):
                if profile_moe:
                    torch.cuda.synchronize()
                    profile_times[name] = (time.perf_counter() - start) * 1000.0

            try:
                if "route" in self.fwd_execution_map:
                    _stage_t0 = _profile_start()
                    shared_expert_output = self.shared_experts_compute(hidden_states)
                    probs, routing_map = self.route(hidden_states, padding_mask)
                    hidden_states, probs = self.preprocess(hidden_states, probs, routing_map)
                    _profile_end("route_preprocess", _stage_t0)

                    if intermediate_tensors is not None:
                        return hidden_states, probs, shared_expert_output

            except MoECudaGraphPartialCaptureSignal as e:
                # This signal is raised from the maybe_skip_or_early_return_by_cudagraph decorator.
                # It means we should early-return from the MoE layer forward pass.
                # This happens when we are partially capturing the CUDA graph of the MoE layer,
                # like cuda_graph_scope=["moe_router", "moe_preprocess"].
                # We need to return the intermediate tensors as CUDA graph outputs.
                return e.get_early_return_outputs(hidden_states, shared_expert_output)

            if "expert_compute" in self.fwd_execution_map:
                if intermediate_tensors is not None:
                    hidden_states, probs = intermediate_tensors

                _stage_t0 = _profile_start()
                dispatched_input, probs = self.dispatch(hidden_states, probs)
                _profile_end("dispatch", _stage_t0)
                _stage_t0 = _profile_start()
                output, mlp_bias = self.routed_experts_compute(dispatched_input, probs)
                _profile_end("expert_compute", _stage_t0)
                assert (
                    mlp_bias is None
                ), f"mlp_bias is not supported for {type(self.token_dispatcher)}"
                _stage_t0 = _profile_start()
                output = self.combine(output)
                _profile_end("combine", _stage_t0)

                if intermediate_tensors is not None:
                    return output, mlp_bias

            if "postprocess" in self.fwd_execution_map:
                if intermediate_tensors is not None:
                    output, shared_expert_output = intermediate_tensors

                _stage_t0 = _profile_start()
                output = self.postprocess(output, shared_expert_output)
                _profile_end("postprocess", _stage_t0)

                if intermediate_tensors is not None:
                    return output

            if profile_rank0:
                total = sum(profile_times.values())
                logger.info(
                    "DD_PROFILE layer=%s mode=%s route_preprocess=%.3fms dispatch=%.3fms expert_compute=%.3fms combine=%.3fms postprocess=%.3fms total=%.3fms",
                    self.layer_number,
                    self.config.gpu_router_mode,
                    profile_times.get("route_preprocess", 0.0),
                    profile_times.get("dispatch", 0.0),
                    profile_times.get("expert_compute", 0.0),
                    profile_times.get("combine", 0.0),
                    profile_times.get("postprocess", 0.0),
                    total,
                )

            return output, mlp_bias

        if self.moe_layer_recompute:
            if self.config.fp8 or self.config.fp4:
                outputs = te_checkpoint(
                    custom_forward,
                    False,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    parallel_state.get_tensor_model_parallel_group(),
                    hidden_states,
                    intermediate_tensors,
                    padding_mask,
                )
            else:
                outputs = tensor_parallel.checkpoint(
                    custom_forward, False, hidden_states, intermediate_tensors, padding_mask
                )
        else:
            outputs = custom_forward(hidden_states, intermediate_tensors, padding_mask)

        return outputs

    def backward_dw(self, routed_experts: bool = True, shared_experts: bool = False):
        """Compute weight gradients for experts and shared experts."""
        if routed_experts:
            self.experts.backward_dw()
        if shared_experts and self.use_shared_expert and not self.shared_expert_overlap:
            self.shared_experts.backward_dw()

    def set_for_recompute_pre_mlp_layernorm(self):
        """Set the MoE layer for recompute pre_mlp_layernorm. Only needed for fp8/fp4."""
        # If shared_experts_recompute is used, nothing needs to be done because the checkpoint
        # function will save the original input tensors.
        if self.shared_experts is not None and not self.shared_experts_recompute:
            from megatron.core.extensions.transformer_engine import set_save_original_input

            set_save_original_input(self.shared_experts.linear_fc1)
