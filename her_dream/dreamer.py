import copy
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR

import her_dream.distributions as dists
import her_dream.goals as goals
import her_dream.networks as networks
import her_dream.peg as peg
import her_dream.rssm as rssm
import her_dream.tools as tools
from her_dream.actor_critic import ActorCritic
from her_dream.networks import Projector
from her_dream.optim import LaProp, clip_grad_agc_
from her_dream.plan2explore import Disagreement
from her_dream.temporal_distance import TemporalDistance
from her_dream.tools import to_f32


class Dreamer(nn.Module):
    def __init__(self, config, obs_space, act_space, reward_function):
        super().__init__()
        self.device = torch.device(config.device)
        self.kl_free = float(config.kl_free)
        self.imag_horizon = int(config.imag_horizon)
        self.goal_imag_horizon = int(config.goal_imag_horizon)
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)
        self.rep_loss = str(config.rep_loss)
        # Vanilla-Dreamer world-model heads (off by default). The reward head is a
        # plain function of the RSSM feature, so it predicts `data["reward"]`
        # marginalized over goals; `imag_reward_source="head"` is therefore meant
        # for non-goal-conditioned baselines, and "goal" stays the default.
        self.use_reward_head = bool(getattr(config, "use_reward_head", False))
        self.use_cont_head = bool(getattr(config, "use_cont_head", False))
        self.imag_reward_source = str(getattr(config, "imag_reward_source", "goal"))
        if self.imag_reward_source not in ("goal", "head", "temporal"):
            raise ValueError(
                f"Unknown imag_reward_source {self.imag_reward_source!r}; expected 'goal', 'head' or 'temporal'."
            )
        if self.imag_reward_source == "head" and not self.use_reward_head:
            raise ValueError("imag_reward_source='head' requires use_reward_head=True.")
        self.goal_type = str(config.goal_type)
        self._goal_spec = goals.make_goal_spec(config)
        self.mission_text = config.mission_text
        self.wm_only = bool(config.wm_only)
        self.freeze_wm = bool(getattr(config, "freeze_wm", False))
        if self.wm_only and self.freeze_wm:
            raise ValueError("wm_only=True and freeze_wm=True are mutually exclusive.")
        # Text-encoder distillation mode: world model and actor-critic are kept
        # fixed, and only the text encoder is trained to predict the (frozen)
        # posterior from the mission text. See train.py (train_text_only=True).
        self.train_text_only = bool(getattr(config, "train_text_only", False))
        if self.train_text_only and (self.wm_only or self.freeze_wm):
            raise ValueError("train_text_only is exclusive with wm_only and freeze_wm.")
        if self.train_text_only and not self.mission_text:
            raise ValueError("train_text_only=True requires mission_text=True.")
        # Plan2Explore world-model pretraining: an ensemble of one-step predictors
        # supplies an intrinsic reward, and a separate goal-agnostic explorer
        # actor-critic collects the data. The task actor-critic is left untouched
        # and trained afterwards on the frozen world model (load_from + freeze_wm).
        self.plan2explore = bool(getattr(config, "plan2explore", False))
        # LEXA: the same explorer and ensemble, but the goal achiever is trained
        # alongside it in imagination instead of afterwards, and the explorer only
        # collects part of the data.
        self.lexa = bool(getattr(config, "lexa", False))
        # Both modes own the explorer; LEXA additionally trains the achiever.
        self.explores = self.plan2explore or self.lexa
        if self.plan2explore and self.lexa:
            raise ValueError("plan2explore and lexa are mutually exclusive; lexa already trains the explorer.")
        if self.explores and (self.wm_only or self.freeze_wm or self.train_text_only):
            raise ValueError("plan2explore/lexa are exclusive with wm_only, freeze_wm and train_text_only.")
        # PEG goal selection (goal_sample="peg", see `peg_goal`). Read leniently so
        # configs saved before the block existed still build an agent.
        peg_cfg = getattr(config, "peg", None)
        if peg_cfg is not None:
            self.peg_candidates = int(peg_cfg.num_candidates)
            self.peg_repeats = int(peg_cfg.repeats)
            self.peg_horizon = peg.planning_horizon(peg_cfg)
            self.peg_search = str(peg_cfg.search)
            if self.peg_search not in peg.SEARCHES:
                raise ValueError(f"Unknown peg.search {self.peg_search!r}; expected one of {peg.SEARCHES}.")
            self.peg_optimization_steps = int(peg_cfg.optimization_steps)
            if self.peg_search in peg.OPTIMIZED_SEARCHES and self.peg_optimization_steps < 1:
                raise ValueError("peg.optimization_steps must be >= 1 for peg.search=mppi|cem.")
            self.peg_mppi_gamma = float(peg_cfg.mppi_gamma)
            self.peg_cem_elite_ratio = float(peg_cfg.cem_elite_ratio)
            self.peg_std_scale = float(peg_cfg.std_scale)
        # Explorer-rollout goal selection (goal_sample=explore_imagination[_refresh],
        # see `explore_goal`); read leniently for the same reason as `peg`.
        explore_goal_cfg = getattr(config, "explore_goal", None)
        self.explore_goal_rollouts = int(explore_goal_cfg.num_rollouts) if explore_goal_cfg is not None else 1
        if self.explore_goal_rollouts < 1:
            raise ValueError(f"explore_goal.num_rollouts must be >= 1, got {self.explore_goal_rollouts}.")
        # Survival filter on imagined goals (see `_regenerate_dead_goals`); 0 is off.
        self.goal_min_survival = float(getattr(config, "goal_min_survival", 0.0))
        self.goal_max_resamples = int(getattr(config, "goal_max_resamples", 10))
        if not 0.0 <= self.goal_min_survival < 1.0:
            raise ValueError(f"goal_min_survival must be in [0, 1), got {self.goal_min_survival}.")
        if self.goal_max_resamples < 1:
            raise ValueError(f"goal_max_resamples must be >= 1, got {self.goal_max_resamples}.")
        if self.goal_min_survival > 0 and not self.use_cont_head:
            raise ValueError("goal_min_survival > 0 requires use_cont_head=True: survival is read off that head.")

        # Cache action-space info for uniform random sampling (wm_only mode).
        # The env wrappers expose Box action spaces with custom `discrete` /
        # `multi_discrete` attributes (set to True) instead of a Discrete `.n`.
        self._act_multi = hasattr(act_space, "multi_discrete")
        self._act_disc = hasattr(act_space, "discrete") and not self._act_multi
        self._act_nvec = tuple(int(d) for d in act_space.shape) if self._act_multi else None
        self._act_n = int(act_space.shape[0]) if self._act_disc else None

        # World model components
        excluded = ("is_first", "is_last", "is_terminal", "reward", "mission")
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items() if k not in excluded}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm.RSSM(
            config.rssm,
            self.embed_size,
            self.act_dim,
        )

        self.reward_function = reward_function
        # World-model heads: predict the replayed reward / continuation from the
        # RSSM feature alone, exactly as vanilla Dreamer does.
        if self.use_reward_head:
            self.reward = networks.MLPHead(config.reward, self.rssm.feat_size)
        if self.use_cont_head:
            self.cont = networks.MLPHead(config.cont, self.rssm.feat_size)

        # Actor-critic components. Everything the policy and the critic need —
        # their frozen clones, the slow target, the return EMA and the goal /
        # threshold input layout — lives in this sub-module, so a second one
        # (an exploration policy) can be added without touching Dreamer.
        self.ac = ActorCritic(
            config,
            self.rssm.feat_size,
            act_space,
            goals.goal_size(self._goal_spec, self.rssm),
        )
        self.act_discrete = self.ac.act_discrete

        # Built after `self.ac` on purpose: construction order fixes the RNG
        # stream and the shared optimizer's parameter order, so an agent without
        # Plan2Explore is bit-identical to one from before this existed.
        if self.explores:
            self.explorer = ActorCritic(config, self.rssm.feat_size, act_space, 0, name="explore")
            self.disag = Disagreement(config, self.rssm.feat_size, self.act_dim, self.rssm)
        if self.imag_reward_source == "temporal":
            self.temporal_distance = TemporalDistance(config, self.rssm.flat_stoch)

        self._loss_scales = dict(config.loss_scales)
        self._loss_scales.update(self.ac.loss_scales(self._loss_scales))
        if self.explores:
            self._loss_scales.update(self.explorer.loss_scales(self._loss_scales))
        self._log_grads = bool(config.log_grads)

        modules = {}
        if not self.freeze_wm and not self.train_text_only:
            modules["rssm"] = self.rssm
            modules["encoder"] = self.encoder
            # World-model heads, so they train under wm_only=True alongside the RSSM.
            if self.use_reward_head:
                modules["reward"] = self.reward
            if self.use_cont_head:
                modules["cont"] = self.cont
        if self.explores:
            # Both modes train the world model, the ensemble and the explorer.
            # plan2explore stops there and leaves the achiever for a later run;
            # LEXA trains it here too, in imagination.
            modules["disag"] = self.disag
            modules.update(self.explorer.optim_modules())
        if self.imag_reward_source == "temporal" and not self.freeze_wm and not self.train_text_only:
            modules["temporal_distance"] = self.temporal_distance
        if not self.wm_only and not self.plan2explore and not self.train_text_only:
            modules.update(self.ac.optim_modules())

        # TODO: Create a method for this block
        if self.rep_loss == "dreamer":
            self.decoder = networks.MultiDecoder(
                config.decoder,
                self.rssm._deter,
                self.rssm.flat_stoch,
                shapes,
            )
            recon = self._loss_scales.pop("recon")
            self._loss_scales.update({k: recon for k in self.decoder.all_keys})
            if not self.freeze_wm and not self.train_text_only:
                modules.update({"decoder": self.decoder})
        elif self.rep_loss == "r2dreamer" or self.rep_loss == "infonce":
            # add projector for latent to embedding
            self.prj = Projector(self.rssm.feat_size, self.embed_size)
            if not self.freeze_wm and not self.train_text_only:
                modules.update({"projector": self.prj})
            self.barlow_lambd = float(config.r2dreamer.lambd)
        elif self.rep_loss == "dreamerpro":
            dpc = config.dreamer_pro
            self.warm_up = int(dpc.warm_up)
            self.num_prototypes = int(dpc.num_prototypes)
            self.proto_dim = int(dpc.proto_dim)
            self.temperature = float(dpc.temperature)
            self.sinkhorn_eps = float(dpc.sinkhorn_eps)
            self.sinkhorn_iters = int(dpc.sinkhorn_iters)
            self.ema_update_every = int(dpc.ema_update_every)
            self.ema_update_fraction = float(dpc.ema_update_fraction)
            self.freeze_prototypes_iters = int(dpc.freeze_prototypes_iters)
            self.aug_max_delta = float(dpc.aug.max_delta)
            self.aug_same_across_time = bool(dpc.aug.same_across_time)
            self.aug_bilinear = bool(dpc.aug.bilinear)

            self._prototypes = nn.Parameter(torch.randn(self.num_prototypes, self.proto_dim))
            self.obs_proj = nn.Linear(self.embed_size, self.proto_dim)
            self.feat_proj = nn.Linear(self.rssm.feat_size, self.proto_dim)
            self._ema_encoder = copy.deepcopy(self.encoder)
            self._ema_obs_proj = copy.deepcopy(self.obs_proj)
            for param in self._ema_encoder.parameters():
                param.requires_grad = False
            for param in self._ema_obs_proj.parameters():
                param.requires_grad = False
            self._ema_updates = 0
            if not self.freeze_wm and not self.train_text_only:
                modules.update({
                    "prototypes": self._prototypes,
                    "obs_proj": self.obs_proj,
                    "feat_proj": self.feat_proj,
                    "ema_encoder": self._ema_encoder,
                    "ema_obs_proj": self._ema_obs_proj,
                })

        # === Text encoder (auxiliar, solo si hay mission en el obs) ===
        if self.mission_text:
            self.text_encoder = networks.TextEncoderGRU(
                config=config.text_encoder,
                stoch=self.rssm._stoch,
                discrete=self.rssm._discrete,
                act=config.rssm.act,
            )
            if self.train_text_only or (not self.wm_only and not self.freeze_wm):
                modules["text_encoder"] = self.text_encoder

        # count number of parameters in each module
        for key, module in modules.items():
            if isinstance(module, nn.Parameter):
                print(f"{module.numel():>14,}: {key}")
            else:
                print(f"{sum(p.numel() for p in module.parameters()):>14,}: {key}")
        self._named_params = OrderedDict()
        for name, module in modules.items():
            if isinstance(module, nn.Parameter):
                self._named_params[name] = module
            else:
                for param_name, param in module.named_parameters():
                    self._named_params[f"{name}.{param_name}"] = param
        print(f"Optimizer has: {sum(p.numel() for p in self._named_params.values())} parameters.")

        def _agc(params):
            clip_grad_agc_(params, float(config.agc), float(config.pmin), foreach=True)

        self._agc = _agc
        self._optimizer = LaProp(
            self._named_params.values(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )
        self._scaler = GradScaler()

        def lr_lambda(step):
            if config.warmup:
                return min(1.0, (step + 1) / config.warmup)
            return 1.0

        self._scheduler = LambdaLR(self._optimizer, lr_lambda=lr_lambda)

        self.train()
        self.clone_and_freeze()
        if self.freeze_wm:
            self._apply_freeze_wm()
        if self.train_text_only:
            self._apply_train_text_only()
        if config.compile:
            print("Compiling update function with torch.compile...")
            self._cal_grad = torch.compile(self._cal_grad, mode="reduce-overhead")

    def clone_and_freeze(self):
        self._frozen_encoder = tools.freeze_clone(self.encoder)
        self._frozen_rssm = tools.freeze_clone(self.rssm)
        self.ac.clone_and_freeze()
        if self.explores:
            self.explorer.clone_and_freeze()
        if self.use_reward_head:
            self._frozen_reward = tools.freeze_clone(self.reward)
        if self.use_cont_head:
            self._frozen_cont = tools.freeze_clone(self.cont)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        # Re-establish shared memory after moving the model to a new device
        self.clone_and_freeze()
        if self.freeze_wm:
            self._apply_freeze_wm()
        if self.train_text_only:
            self._apply_train_text_only()
        return self

    def _apply_freeze_wm(self):
        """Disable gradients on all world-model parameters.

        Targets the live encoder/RSSM, the reward/continue heads and any auxiliary
        modules tied to the representation loss (decoder, projector, dreamerpro
        buffers) plus the text encoder. The frozen `_frozen_*` clones already have
        requires_grad disabled by `clone_and_freeze`.
        """
        for module in (self.encoder, self.rssm):
            for param in module.parameters():
                param.requires_grad_(False)
        if self.use_reward_head:
            for param in self.reward.parameters():
                param.requires_grad_(False)
        if self.use_cont_head:
            for param in self.cont.parameters():
                param.requires_grad_(False)
        for name in ("disag", "temporal_distance"):
            if hasattr(self, name):
                for param in getattr(self, name).parameters():
                    param.requires_grad_(False)
        if self.rep_loss == "dreamer" and hasattr(self, "decoder"):
            for param in self.decoder.parameters():
                param.requires_grad_(False)
        if self.rep_loss in ("r2dreamer", "infonce") and hasattr(self, "prj"):
            for param in self.prj.parameters():
                param.requires_grad_(False)
        if self.rep_loss == "dreamerpro":
            self._prototypes.requires_grad_(False)
            for module in (self.obs_proj, self.feat_proj, self._ema_encoder, self._ema_obs_proj):
                for param in module.parameters():
                    param.requires_grad_(False)
        if self.mission_text and hasattr(self, "text_encoder"):
            for param in self.text_encoder.parameters():
                param.requires_grad_(False)

    def _apply_train_text_only(self):
        """Freeze everything except the text encoder.

        Distillation mode: the world model and actor-critic stay fixed and only
        the `TextEncoderGRU` is optimized. Mirrors `_apply_freeze_wm` but also
        freezes the actor/value and explicitly keeps the text encoder trainable.
        """
        self._apply_freeze_wm()  # freezes encoder/rssm/rep modules + text encoder
        self.ac.freeze()
        # Re-enable the text encoder, which _apply_freeze_wm just disabled.
        for param in self.text_encoder.parameters():
            param.requires_grad_(True)

    @torch.no_grad()
    def act(self, obs, state, eval=False, random=False, explore=None):
        """Policy inference step.

        When `random=True`, the actor is bypassed and a uniform one-hot action
        is sampled. The WM forward pass (encoder + obs_step) still runs so the
        agent_state (stoch/deter) is updated consistently for the buffer.

        `explore` is a (B,) bool mask selecting the exploration policy per env,
        which is how LEXA splits data collection between the explorer and the
        achiever. It is ignored unless an explorer exists; `None` means "all
        explorer" under Plan2Explore pretraining and "all achiever" otherwise.
        """
        # obs: dict of (B, *), state: (stoch: (B, S, K), deter: (B, D), prev_action: (B, A))
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        # (B, E)
        embed = self._frozen_encoder(p_obs)
        prev_stoch, prev_deter, prev_action = (
            state["stoch"],
            state["deter"],
            state["prev_action"],
        )
        # (B, S, K), (B, D)
        stoch, deter, logit = self._frozen_rssm.obs_step(prev_stoch, prev_deter, prev_action, embed, obs["is_first"])
        obs_step_sample_log_prob = self._frozen_rssm.get_dist(logit).log_prob(stoch)[0]
        # (B, F)
        feat = self._frozen_rssm.get_feat(stoch, deter)

        B = stoch.shape[0]
        action = self._random_action(B) if random else self._policy_action(feat, obs.get("goal"), eval, explore)
        state_dict = {"stoch": stoch, "deter": deter, "prev_action": action}
        if goals.stashes_logit(self._goal_spec):
            state_dict["logit"] = logit
        return (
            action,
            TensorDict(
                state_dict,
                batch_size=state.batch_size,
            ),
            {"obs_step_sample_log_prob": obs_step_sample_log_prob},
        )

    def _policy_action(self, feat, goal, eval, explore):
        """Sample an action from the achiever, the explorer, or a mix of both."""

        def sample(actor_critic, goal):
            dist = actor_critic.frozen_policy(feat, goal)
            return dist.mode if eval else dist.rsample()

        if self.plan2explore:
            # Pretraining collects everything with the goal-agnostic explorer.
            return sample(self.explorer, None)
        if not self.lexa or explore is None or not explore.any():
            return sample(self.ac, goal)
        if explore.all():
            return sample(self.explorer, None)
        # Mixed batch: envs run independent episodes, so both policies run and
        # the mask picks per env.
        return torch.where(explore.reshape(-1, 1), sample(self.explorer, None), sample(self.ac, goal))

    @torch.no_grad()
    def imagine_goal(self, obs, state=None):
        """Sample goals by imagining `goal_imag_horizon` random-action steps from the given observations.

        Used by goal_sample="imagination": at episode start, the world model is
        rolled out from the first observation and the z sampled after
        `goal_imag_horizon` steps becomes the episode goal, so the goal is reachable
        from the current episode by construction. The rollout uses uniformly
        random actions, so the goal distribution does not depend on the actor.

        Also used by goal_sample="imagination_refresh", which re-imagines the goal
        every `goal_refresh_every` agent steps mid-episode. There the rollout must
        start from the agent's history, so the running agent `state` is passed
        and the obs is filtered onto it as `act` does. The deterministic state
        matches the agent's; the stoch is an independent posterior draw, so it
        can differ from the one `act` samples for the same obs (as it already
        does for plain "imagination" at is_first).

        With `goal_min_survival` > 0, goals whose rollout probably crossed a
        terminal state (lava) are imagined again (`_regenerate_dead_goals`).

        Args:
            obs: dict of (N, 1, *) current transitions of the envs that need a
                fresh goal. Must be a copy: preprocess modifies it in place.
            state: optional agent state (stoch (N, S, K), deter (N, D),
                prev_action (N, A)) before observing `obs`. None starts from
                the initial state, which is only right when `obs` is the
                first transition of the episode. Envs whose `obs` has
                is_first=True are reset by obs_step either way.

        Returns:
            (goal, metrics): the (N, S, K) float32 goals on self.device, and the
            survival statistics of `_regenerate_dead_goals` (empty without the
            continue head).
        """
        torch.compiler.cudagraph_mark_step_begin()
        N = obs["is_first"].shape[0]
        # (N, S, K), (N, D)
        start_stoch, start_deter, start_logit = self._observe_start(obs, state)

        def rollout(idx):
            n = idx.shape[0]
            stoch, deter, logit, survival = self._imagine_goal_states(
                start_stoch[idx], start_deter[idx], start_logit[idx], lambda feat: self._random_action(n)
            )
            return {"stoch": stoch, "logit": logit, "survival": survival}

        end, metrics = self._regenerate_dead_goals(rollout, N)
        # goal_repr selects sample (stoch) / mode (argmax one-hot) / raw logit, so the
        # goal matches whatever the reward function compares against.
        return goals.goal_from_latent(self._goal_spec, stoch=end["stoch"], logit=end["logit"]), metrics

    def _imagine_goal_states(self, stoch, deter, logit, policy):
        """Roll the frozen WM `goal_imag_horizon` steps under `policy(feat)`.

        Returns:
            The final stoch (B, S, K), deter (B, D), logit (B, S, K), and the
            (B,) probability of surviving the whole rollout: the product of the
            continue head over every imagined step. The product is needed because
            the world model keeps imagining after a death and the head reads those
            later states as alive again, so the final state alone hides it. All
            ones without the continue head.
        """
        survival = torch.ones(stoch.shape[0], device=self.device)
        for _ in range(self.goal_imag_horizon):
            action = policy(self._frozen_rssm.get_feat(stoch, deter))
            stoch, deter, logit = self._frozen_rssm.img_step(stoch, deter, action)
            if self.use_cont_head:
                feat = self._frozen_rssm.get_feat(stoch, deter)
                survival = survival * to_f32(self._frozen_cont(feat).mean).squeeze(-1)
        return stoch, deter, logit, survival

    def _regenerate_dead_goals(self, rollout, N):
        """Imagine goals for N envs, redoing those that probably crossed a death.

        Envs whose rollout survives with probability below `goal_min_survival`
        are rolled out again, up to `goal_max_resamples` times. An env that never
        passes (e.g. one boxed in by lava) keeps its safest attempt, so every env
        always gets a goal. With the filter off, `rollout` runs exactly once.

        Args:
            rollout: maps (n,) env indices to a dict of (n, ...) tensors with a
                "survival" (n,) entry.

        Returns:
            (kept, metrics): the dict for all N envs, and scalars: "survival" of
            the kept goals, "rejected" (fraction of first attempts below the
            threshold) and "unsafe" (fraction still below it at the end).
            Empty metrics without the continue head.
        """
        kept = rollout(torch.arange(N, device=self.device))
        rejected = kept["survival"] < self.goal_min_survival
        metrics = {"rejected": to_f32(rejected).mean()}
        if self.goal_min_survival > 0:
            for _ in range(self.goal_max_resamples):
                pending = (kept["survival"] < self.goal_min_survival).nonzero(as_tuple=True)[0]
                if pending.numel() == 0:
                    break
                new = rollout(pending)
                better = new["survival"] > kept["survival"][pending]
                for key, value in new.items():
                    kept[key][pending[better]] = value[better]
        metrics["unsafe"] = to_f32(kept["survival"] < self.goal_min_survival).mean()
        metrics["survival"] = kept["survival"].mean()
        return kept, metrics if self.use_cont_head else {}

    def _observe_start(self, obs, state=None):
        """Posterior of the frozen WM at `obs`, the start of a goal-imagination rollout.

        Args:
            obs: dict of (N, 1, *) transitions. Must be a copy: preprocess
                modifies it in place.
            state: optional agent state (stoch, deter, prev_action) before
                observing `obs`; None starts from the initial state. Envs whose
                `obs` has is_first=True are reset by obs_step either way.

        Returns:
            stoch (N, S, K), deter (N, D), logit (N, S, K).
        """
        p_obs = self.preprocess(obs)
        # (N, E)
        embed = self._frozen_encoder(p_obs)
        N = obs["is_first"].shape[0]
        if state is None:
            # is_first=True makes obs_step zero out the initial state and action.
            stoch, deter = self._frozen_rssm.initial(N)
            prev_action = torch.zeros(N, self.act_dim, dtype=torch.float32, device=self.device)
        else:
            stoch, deter, prev_action = state["stoch"], state["deter"], state["prev_action"]
        return self._frozen_rssm.obs_step(stoch, deter, prev_action, embed, obs["is_first"])

    @torch.no_grad()
    def explore_goal(self, obs, state=None):
        """Pick a goal among explorer rollouts by exploration potential.

        Used by goal_sample="explore_imagination" (at episode start) and
        "explore_imagination_refresh" (also every `goal_refresh_every` steps, from
        the running agent `state`). From the posterior at `obs`, the frozen
        explorer is rolled out `explore_goal.num_rollouts` times for
        `goal_imag_horizon` imagined steps; the rollout whose final state scores
        highest under `_peg_score` (the explorer critic's value) gives the goal,
        its final latent converted per `goal_repr`. PEG-like selection, but the
        candidates are explorer trajectories rather than achiever pursuits of
        random goals, and there is no MPPI/CEM refit.

        With `goal_min_survival` > 0, only rollouts that probably never crossed a
        terminal state (lava) compete; an env where none qualifies gets a whole
        new batch of rollouts (`_regenerate_dead_goals`).

        Args:
            obs: dict of (N, 1, *) current transitions of the envs that need a
                fresh goal. Must be a copy: preprocess modifies it in place.
            state: optional agent state before observing `obs`, as in
                `imagine_goal`. None is only right at is_first.

        Returns:
            (goal, metrics): the (N, S, K) chosen goals on self.device, and
            scalar statistics of the rollout scores.
        """
        if not self.explores:
            raise ValueError(
                "explore_goal requires plan2explore=True or lexa=True: it rolls out and scores with the explorer."
            )
        torch.compiler.cudagraph_mark_step_begin()
        N = obs["is_first"].shape[0]
        M = self.explore_goal_rollouts
        # (N, S, K), (N, D)
        start = self._observe_start(obs, state)

        def rollout(idx):
            n = idx.shape[0]
            # Rollout batch ordered (env, rollout), all from the same posterior.
            # Only the final state is scored and kept, so the trajectory is not stored.
            # (n*M, S, K), (n*M, D), (n*M, S, K), (n*M,)
            stoch, deter, logit, survival = self._imagine_goal_states(
                *(x[idx].repeat_interleave(M, dim=0) for x in start),
                lambda feat: self.explorer.frozen_policy(feat, None).rsample(),
            )
            # (n, M)
            scores = to_f32(self._peg_score(self._frozen_rssm.get_feat(stoch, deter))).reshape(n, M)
            survival = survival.reshape(n, M)
            alive = survival >= self.goal_min_survival
            # Best-scoring survivor, or the safest rollout where none survives.
            best = torch.where(
                alive.any(dim=-1),
                scores.masked_fill(~alive, -torch.inf).argmax(dim=-1),
                survival.argmax(dim=-1),
            )
            rows = torch.arange(n, device=self.device)
            pick = rows * M + best
            return {
                "stoch": stoch[pick],
                "logit": logit[pick],
                "survival": survival[rows, best],
                "scores": scores,
                "best_score": scores[rows, best],
            }

        end, survival_metrics = self._regenerate_dead_goals(rollout, N)
        # goal_repr selects sample / argmax one-hot / logit / prob of the chosen end state.
        chosen = goals.goal_from_latent(self._goal_spec, stoch=end["stoch"], logit=end["logit"])
        scores, best_score = end["scores"], end["best_score"]
        metrics = {
            "score_best": best_score.mean(),
            "score_mean": scores.mean(),
            "score_std": scores.std(dim=-1).mean() if M > 1 else torch.zeros((), device=self.device),
            "score_gap": (best_score - scores.mean(dim=-1)).mean(),
            **survival_metrics,
        }
        return chosen, metrics

    @torch.no_grad()
    def peg_goal(self, obs, candidates=None):
        """Pick each episode's goal by its imagined exploration potential (PEG).

        Used by goal_sample="peg". From the posterior of each episode's first
        observation, the frozen achiever pursues each candidate goal for
        `peg_horizon` imagined steps, `peg.repeats` times; the candidate whose
        end states score highest under `_peg_score` (averaged over repeats)
        becomes the goal.

        Args:
            obs: dict of (N, 1, *) first transitions (is_first=True) of the envs
                that need a fresh goal. Must be a copy: preprocess modifies it in
                place.
            candidates: optional (N, C, *goal_shape) goals to choose from, e.g.
                the replay-buffer z the trainer draws for peg.search="buffer".
                None uses `peg.search`: "mppi"/"cem" run PEG's optimizer over
                goal logits (`_peg_optimize`); otherwise `peg.num_candidates`
                random z goals are drawn per env (`peg.random_candidates`) —
                also the fallback for "buffer" while the buffer is empty.

        Returns:
            (goal, metrics): the (N, *goal_shape) chosen goals on self.device, and
            scalar statistics of the candidate scores.
        """
        stoch, deter, logit = self._peg_start(obs)
        N = stoch.shape[0]
        if candidates is None and self.peg_search in peg.OPTIMIZED_SEARCHES:
            return self._peg_optimize(stoch, deter, logit)
        if candidates is None:
            C = self.peg_candidates
            # Drawn per env, not shared.
            candidates = peg.random_candidates(
                self._goal_spec, N * C, self.rssm._stoch, self.rssm._discrete, self.device
            )
            candidates = candidates.reshape(N, C, *candidates.shape[1:])
        scores = self._peg_scores(stoch, deter, candidates)
        return self._peg_select(candidates, scores)

    def _peg_optimize(self, stoch, deter, logit):
        """PEG's MPPI/CEM goal search, over a Gaussian on z logits.

        Per env, the Gaussian starts at the current state — the first
        observation's posterior logits, as PEG starts from the current
        observation — with std `peg.std_scale`. Each of `peg.optimization_steps`
        iterations samples `peg.num_candidates` logit vectors, turns each into a
        goal with a `OneHotDist` draw (`_goal_from_logits`), scores the goals
        like any other candidates, and refits the Gaussian on the logits
        (`peg.refit`). As in PEG, the goal is then a sample of the final
        distribution, not the best candidate seen.

        Returns:
            (goal, metrics) as `peg_goal`; the score statistics are those of the
            last iteration's candidates, plus the final mean search std.
        """
        N, C = stoch.shape[0], self.peg_candidates
        # (N, R, K) with R = 1 for scope="first_row", else S.
        mean = logit[:, :1] if self._goal_spec.scope == "first_row" else logit
        mean = to_f32(mean)
        std = torch.full_like(mean, self.peg_std_scale)
        for _ in range(self.peg_optimization_steps):
            # (N, C, R, K)
            samples = mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(N, C, *mean.shape[1:], device=self.device)
            candidates = self._goal_from_logits(samples)
            scores = self._peg_scores(stoch, deter, candidates)
            mean, std = peg.refit(self.peg_search, samples, scores, self.peg_mppi_gamma, self.peg_cem_elite_ratio)
        _, metrics = self._peg_select(candidates, scores)
        final = mean + std * torch.randn_like(mean)
        goal = self._goal_from_logits(final.unsqueeze(1))[:, 0]
        metrics["search_std"] = std.mean()
        return goal, metrics

    def _goal_from_logits(self, logits):
        """(..., R, K) logits -> goals: a `OneHotDist` sample (same unimix as the RSSM), per `goal_repr`.

        R is S, or 1 for scope="first_row", whose single row is squeezed out.
        """
        stoch = self._frozen_rssm.get_dist(logits).rsample()
        goal = goals.goal_from_latent(self._goal_spec, stoch=stoch, logit=logits)
        return goal[..., 0, :] if self._goal_spec.scope == "first_row" else goal

    def _peg_start(self, obs):
        """Posterior of each episode's first observation: (N, S, K), (N, D), (N, S, K) logit."""
        if not self.lexa:
            raise ValueError("peg_goal requires lexa=True: it rolls out the achiever and scores with the explorer.")
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        # (N, E)
        embed = self._frozen_encoder(p_obs)
        N = obs["is_first"].shape[0]
        stoch, deter = self._frozen_rssm.initial(N)
        prev_action = torch.zeros(N, self.act_dim, dtype=torch.float32, device=self.device)
        return self._frozen_rssm.obs_step(stoch, deter, prev_action, embed, obs["is_first"])

    def _peg_scores(self, stoch, deter, candidates):
        """Score (N, C, *goal_shape) candidates from (N, ...) start states -> (N, C).

        The achiever pursues every candidate `peg.repeats` times for
        `peg_horizon` imagined steps; `_peg_score` of the end states, averaged
        over repeats, is the candidate's score.
        """
        N, C = candidates.shape[:2]
        M = self.peg_repeats
        # Rollout batch ordered (env, candidate, repeat).
        # (N*C*M, S, K), (N*C*M, D), (N*C*M, *goal_shape)
        stoch = stoch.repeat_interleave(C * M, dim=0)
        deter = deter.repeat_interleave(C * M, dim=0)
        goal = candidates.reshape(N * C, *candidates.shape[2:]).repeat_interleave(M, dim=0)
        # Only the final state is scored, so the trajectory is not kept.
        for _ in range(self.peg_horizon):
            feat = self._frozen_rssm.get_feat(stoch, deter)
            action = self.ac.frozen_policy(feat, goal).rsample()
            stoch, deter, _ = self._frozen_rssm.img_step(stoch, deter, action)
        # (N*C*M, F)
        final_feat = self._frozen_rssm.get_feat(stoch, deter)
        return to_f32(self._peg_score(final_feat)).reshape(N, C, M).mean(dim=-1)

    def _peg_select(self, candidates, scores):
        """The best of (N, C, *goal_shape) candidates per env under (N, C) scores, plus score stats."""
        N, C = scores.shape
        best = scores.argmax(dim=-1)
        chosen = candidates[torch.arange(N, device=candidates.device), best]
        best_score = scores.max(dim=-1).values
        metrics = {
            "score_best": best_score.mean(),
            "score_mean": scores.mean(),
            "score_std": scores.std(dim=-1).mean() if C > 1 else torch.zeros((), device=scores.device),
            "score_gap": (best_score - scores.mean(dim=-1)).mean(),
        }
        return chosen, metrics

    def _peg_score(self, feat):
        """Exploration potential of imagined end states, (B, F) -> (B,).

        PEG's criterion: the explorer critic's value there, i.e. the intrinsic
        return the explorer expects if it takes over from that state. Scores the
        achiever's end states for `peg_goal` and the explorer's for
        `explore_goal`. This is the seam for trying other selection criteria.
        """
        return self.explorer._frozen_value(self.explorer.policy_input(feat, None)).mode.squeeze(-1)

    @torch.no_grad()
    def encode_observation(self, obs):
        """Encode an observation into a z with the frozen world model.

        Used by goal_sample="image": the env renders the observation of the
        desired state (see envs.goal_image.GoalImageGenerator) and a single
        posterior step from the initial latent state maps it to z — the same
        first step as `imagine_goal`, without the policy rollout.

        Args:
            obs: dict with "image" (N, H, W, C) uint8 plus any mlp keys the
                encoder uses (e.g. "direction" (N, 4) one-hot).

        Returns:
            (N, S, K) float32 one-hot goal on self.device.
        """
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        # (N, E)
        embed = self._frozen_encoder(p_obs)
        N = embed.shape[0]
        stoch, deter = self._frozen_rssm.initial(N)
        prev_action = torch.zeros(N, self.act_dim, dtype=torch.float32, device=self.device)
        is_first = torch.ones(N, dtype=torch.bool, device=self.device)
        # (N, S, K), (N, D), (N, S, K)
        stoch, _, logit = self._frozen_rssm.obs_step(stoch, deter, prev_action, embed, is_first)
        # goal_repr selects sample (stoch) / mode (argmax one-hot) / raw logit.
        return goals.goal_from_latent(self._goal_spec, stoch=stoch, logit=logit)

    @torch.no_grad()
    def _random_action(self, B):
        """Sample uniform actions in the format the env expects.

        Discrete: one-hot of size n.
        Multi-discrete: per-group one-hot, concatenated.
        Continuous: uniform in [-1, 1] (env post-scales via ScaleBox).
        """
        if self._act_n is not None:
            idx = torch.randint(0, self._act_n, (B,), device=self.device)
            return F.one_hot(idx, self._act_n).to(torch.float32)
        if self._act_multi:
            parts = []
            for dim in self._act_nvec:
                idx = torch.randint(0, dim, (B,), device=self.device)
                parts.append(F.one_hot(idx, dim).to(torch.float32))
            return torch.cat(parts, dim=-1)
        return torch.empty(B, self.act_dim, device=self.device).uniform_(-1.0, 1.0)

    @torch.no_grad()
    def get_initial_state(self, B):
        stoch, deter = self.rssm.initial(B)
        action = torch.zeros(B, self.act_dim, dtype=torch.float32, device=self.device)
        return TensorDict({"stoch": stoch, "deter": deter, "prev_action": action}, batch_size=(B,))

    @torch.no_grad()
    def video_pred(self, data, initial):
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        return self._video_pred(p_data, initial)

    def _video_pred(self, data, initial):
        """Video prediction utility."""
        if self.rep_loss != "dreamer":
            raise NotImplementedError("video_pred requires decoder and is only supported when rep_loss == 'dreamer'.")

        B = min(data["action"].shape[0], 6)
        # (B, T, E)
        embed = self.encoder(data)

        post_stoch, post_deter, _ = self.rssm.observe(
            embed[:B, :5],
            data["action"][:B, :5],
            tuple(val[:B] for val in initial),
            data["is_first"][:B, :5],
        )
        recon = self.decoder(post_stoch, post_deter)["image"].mode[:B]
        init_stoch, init_deter = post_stoch[:, -1], post_deter[:, -1]
        prior_stoch, prior_deter = self.rssm.imagine_with_action(
            init_stoch,
            init_deter,
            data["action"][:B, 5:],
        )
        openl = self.decoder(prior_stoch, prior_deter)["image"].mode
        model = torch.cat([recon[:, :5], openl], 1)
        truth = data["image"][:B]
        error = (model - truth + 1.0) / 2.0
        return torch.cat([truth, model, error], 2)

    def update(self, replay_buffer):
        """Sample a batch from replay and perform one optimization step."""
        data, index, initial = replay_buffer.sample()
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        # Only the actor-critics being trained: Plan2Explore pretraining leaves
        # the achiever untouched, and mixing an untrained critic into its own
        # target would just accumulate rounding drift. LEXA trains both.
        if self.explores:
            self.explorer.update_slow_target()
        if not self.plan2explore:
            self.ac.update_slow_target()
        if self.rep_loss == "dreamerpro":
            self.ema_update()
        metrics = {}
        with autocast(device_type=self.device.type, dtype=torch.float16):
            (stoch, deter), mets = self._cal_grad(p_data, initial)
        self._scaler.unscale_(self._optimizer)  # unscale grads in params
        if (
            self.rep_loss == "dreamerpro"
            and self._ema_updates < self.freeze_prototypes_iters
            and self._prototypes.grad is not None
        ):
            self._prototypes.grad.zero_()
        if self._log_grads:
            old_params = [p.data.clone().detach() for p in self._named_params.values()]
            grads = [p.grad for p in self._named_params.values() if p.grad is not None]  # log grads before clipping
            grad_norm = tools.compute_global_norm(grads)
            grad_rms = tools.compute_rms(grads)
            mets["opt/grad_norm"] = grad_norm
            mets["opt/grad_rms"] = grad_rms
        self._agc(self._named_params.values())  # clipping
        self._scaler.step(self._optimizer)  # update params
        self._scaler.update()  # adjust scale
        self._scheduler.step()  # increment scheduler
        self._optimizer.zero_grad(set_to_none=True)  # reset grads
        mets["opt/lr"] = self._scheduler.get_lr()[0]
        mets["opt/lr_last"] = self._scheduler.get_last_lr()[0]
        mets["opt/grad_scale"] = self._scaler.get_scale()
        if self._log_grads:
            updates = [(new - old) for (new, old) in zip(self._named_params.values(), old_params)]
            update_rms = tools.compute_rms(updates)
            params_rms = tools.compute_rms(self._named_params.values())
            mets["opt/param_rms"] = params_rms
            mets["opt/update_rms"] = update_rms
        metrics.update(mets)
        # update latent vectors in replay buffer
        replay_buffer.update(index, stoch.detach(), deter.detach())
        return metrics

    def _cal_grad(self, data, initial):
        """Compute gradients for one batch.

        Notes
        -----
        This function computes:
        1) World model loss (dynamics + representation)
        2) Optional representation loss variants (Dreamer, R2-Dreamer, InfoNCE, DreamerPro)
        3) Imagination rollouts for actor-critic updates
        4) Replay-based value learning
        """
        # data: dict of (B, T, *), initial: (stoch: (B, S, K), deter: (B, D))
        losses = {}
        metrics = {}
        B, T = data.shape

        # === World model: posterior rollout and KL losses ===
        if self.freeze_wm or self.train_text_only:
            # No grads anywhere through the WM. All representation / KL losses
            # are skipped — only the actor-critic branch below runs (freeze_wm),
            # or only the text encoder is trained (train_text_only).
            with torch.no_grad():
                embed = self.encoder(data)
                post_stoch, post_deter, post_logit = self.rssm.observe(embed, data["action"], initial, data["is_first"])
            if self.train_text_only:
                # Distill the text encoder against the frozen WM posterior. The
                # posterior is a fixed (no-grad) target; gradients flow only into
                # the text encoder. Imagination and actor-critic are skipped.
                text_logit = self.text_encoder(data["mission"])  # (B, T, S, K)
                text_kl = dists.kl(post_logit, text_logit).sum(-1)  # (B, T, S)
                text_kl = torch.clip(text_kl, min=self.kl_free)
                losses["text_kl"] = torch.mean(text_kl)
                metrics["text_kl"] = losses["text_kl"].detach()
                total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
                self._scaler.scale(total_loss).backward()
                metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
                metrics.update({"opt/loss": total_loss})
                return (post_stoch, post_deter), metrics
        else:
            # (B, T, E)
            embed = self.encoder(data)
            # (B, T, S, K), (B, T, D), (B, T, S, K)
            post_stoch, post_deter, post_logit = self.rssm.observe(embed, data["action"], initial, data["is_first"])
            # (B, T, S, K)
            _, prior_logit = self.rssm.prior(post_deter)
            dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
            losses["dyn"] = torch.mean(dyn_loss)
            losses["rep"] = torch.mean(rep_loss)

            # === Text KL loss (auxiliar) ===
            # El text encoder aprende a predecir el z del agente desde el texto.
            # detach en post_logit: la loss no modifica el world model, solo entrena text_encoder.
            if self.mission_text and not self.wm_only:
                # data["mission"]: (B, T, L) int8 token ids — TextEncoderGRU
                # promotes to long and materialises the one-hot internally.
                text_logit = self.text_encoder(data["mission"])  # (B, T, S, K)
                text_kl = dists.kl(post_logit.detach(), text_logit).sum(-1)  # (B, T, S)
                text_kl = torch.clip(text_kl, min=self.kl_free)
                losses["text_kl"] = torch.mean(text_kl)
                metrics["text_kl"] = losses["text_kl"].detach()

            # === Representation / auxiliary losses ===
            # (B, T, F)
            feat = self.rssm.get_feat(post_stoch, post_deter)

            # === Reward / continue heads (vanilla Dreamer, optional) ===
            # Placed inside this branch so freeze_wm / train_text_only (which take
            # the no-grad path above) skip them, while wm_only still trains them.
            if self.use_reward_head:
                losses["rew"] = torch.mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
            if self.use_cont_head:
                cont = 1.0 - to_f32(data["is_terminal"])
                losses["con"] = torch.mean(-self.cont(feat).log_prob(cont))

            # === Plan2Explore ensemble (optional) ===
            # Same placement rationale as the heads: trained whenever the world
            # model is, skipped under freeze_wm / train_text_only.
            if self.explores:
                target = self.disag.target_from(post_stoch, post_deter, feat, post_logit)
                losses["disag"], disag_metrics = self.disag.loss(feat, data["action"], target)
                metrics.update(disag_metrics)

            # log
            metrics["dyn_entropy"] = torch.mean(self.rssm.get_dist(prior_logit).entropy())
            metrics["rep_entropy"] = torch.mean(self.rssm.get_dist(post_logit).entropy())

        # TODO: Create a method for this block
        if self.freeze_wm:
            pass
        elif self.rep_loss == "dreamer":
            recon_losses = {
                key: torch.mean(-dist.log_prob(data[key])) for key, dist in self.decoder(post_stoch, post_deter).items()
            }
            losses.update(recon_losses)
        elif self.rep_loss == "r2dreamer":
            # R2-Dreamer: Barlow Twins style redundancy reduction between latent features and encoder embeddings.
            # Flatten batch/time dims for a single cross-correlation matrix.
            # (B, T, F) -> (B*T, F)
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            # (B, T, E) -> (B*T, E)
            x2 = embed.reshape(B * T, -1).detach()  # this detach is important

            x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
            x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)

            c = torch.mm(x1_norm.T, x2_norm) / (B * T)
            invariance_loss = (torch.diagonal(c) - 1.0).pow(2).sum()
            off_diag_mask = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)
            redundancy_loss = c[off_diag_mask].pow(2).sum()
            losses["barlow"] = invariance_loss + self.barlow_lambd * redundancy_loss
        elif self.rep_loss == "infonce":
            # Contrastive (InfoNCE) objective between projected latent features and encoder embeddings.
            # (B, T, F) -> (B*T, F)
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            # (B, T, E) -> (B*T, E)
            x2 = embed.reshape(B * T, -1).detach()  # this detach is important
            logits = torch.matmul(x1, x2.T)
            norm_logits = logits - torch.max(logits, 1)[0][:, None]
            labels = torch.arange(norm_logits.shape[0]).long().to(self.device)
            losses["infonce"] = torch.nn.functional.cross_entropy(norm_logits, labels)
        elif self.rep_loss == "dreamerpro":
            # DreamerPro uses augmentation + EMA targets + Sinkhorn assignment.
            with torch.no_grad():
                data_aug = self.augment_data(data)
                initial_aug = (
                    # (B, ...) -> (2B, ...)
                    torch.cat([initial[0], initial[0]], dim=0),
                    torch.cat([initial[1], initial[1]], dim=0),
                )
                ema_proj = self.ema_proj(data_aug)

            embed_aug = self.encoder(data_aug)
            post_stoch_aug, post_deter_aug, _ = self.rssm.observe(
                embed_aug, data_aug["action"], initial_aug, data_aug["is_first"]
            )
            proto_losses = self.proto_loss(post_stoch_aug, post_deter_aug, embed_aug, ema_proj)
            losses.update(proto_losses)
        else:
            raise NotImplementedError

        # === Imagination rollout for actor-critic ===
        # Skipped entirely in wm_only mode: actor and value are frozen, so
        # policy/value/repval losses would only waste compute.
        if self.explores:
            explore_losses, explore_metrics = self._explore_losses(post_stoch, post_deter)
            losses.update(explore_losses)
            metrics.update(explore_metrics)
        if self.plan2explore:
            # Pretraining stops here: the achiever is trained in a later run.
            total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
            self._scaler.scale(total_loss).backward()
            metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
            metrics.update({"opt/loss": total_loss})
            return (post_stoch, post_deter), metrics

        if self.wm_only:
            total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
            self._scaler.scale(total_loss).backward()
            metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
            metrics.update({"opt/loss": total_loss})
            return (post_stoch, post_deter), metrics

        # (B*T, S, K), (B*T, D)
        start = (
            post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
            post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
        )
        # (B, T, ...) -> (B*T, ...)
        goal = data["goal"].reshape(-1, *data["goal"].shape[2:])
        imag_feat, imag_action, imag_logit = self._imagine(start, self.imag_horizon + 1, goal, self.ac)
        imag_feat, imag_action, imag_logit = imag_feat.detach(), imag_action.detach(), imag_logit.detach()

        # (B*T, T_imag, 1)
        S, K = self.rssm._stoch, self.rssm._discrete
        get_stoch_from_feat = lambda x: x[..., : S * K].reshape(*x.shape[:-1], S, K)  # noqa: E731
        imag_stoch = get_stoch_from_feat(imag_feat)
        imag_reward = self._imagination_reward(imag_feat, imag_stoch, imag_logit, goal)

        # (B*T, T_imag, 1)
        imag_reward = to_f32(imag_reward)
        imag_cont = to_f32(self._imagination_cont(imag_feat))

        imag_losses, imag_metrics, ret = self.ac.imagination_loss(imag_feat, imag_action, imag_reward, imag_cont, goal)
        losses.update(imag_losses)
        metrics.update(imag_metrics)

        # The temporal-distance predictor learns on the same imagined rollout it
        # scores, so it is fitted to the distribution the reward is read on.
        if self.imag_reward_source == "temporal":
            losses["temporal"], temporal_metrics = self.temporal_distance.loss(imag_stoch)
            metrics.update(temporal_metrics)

        if self.lexa:
            # LEXA trains the achiever purely in imagination. The replay-value
            # loss is fed data["reward"], the analytic goal reward, which is not
            # the objective the achiever is being trained on here.
            total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
            self._scaler.scale(total_loss).backward()
            metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
            metrics.update({"opt/loss": total_loss})
            return (post_stoch, post_deter), metrics

        # === Replay-based value learning (keep gradients through world model) ===
        last, term, reward = (
            to_f32(data["is_last"]),
            to_f32(data["is_terminal"]),
            to_f32(data["reward"]),
        )
        feat = self.rssm.get_feat(post_stoch, post_deter)  # (B, T, F)
        boot = ret[:, 0].reshape(B, T, 1)
        replay_losses, replay_metrics = self.ac.replay_value_loss(
            feat, data["goal"], last, term, reward, boot, goal_switch=data.get("goal_switch", None)
        )
        losses.update(replay_losses)
        metrics.update(replay_metrics)

        total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
        self._scaler.scale(total_loss).backward()

        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics.update({"opt/loss": total_loss})
        return (post_stoch, post_deter), metrics

    def _explore_losses(self, post_stoch, post_deter):
        """Imagine under the explorer and score it with ensemble disagreement.

        The task actor-critic is not touched, and there is no replay-value loss:
        `data["reward"]` is the goal reward, which means nothing to an explorer.
        """
        start = (
            post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
            post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
        )
        imag_feat, imag_action, _ = self._imagine(start, self.imag_horizon + 1, None, self.explorer)
        imag_feat, imag_action = imag_feat.detach(), imag_action.detach()

        # (B*T, T_imag, 1)
        imag_reward, metrics = self.disag.intrinsic_reward(imag_feat, imag_action)
        imag_reward = to_f32(imag_reward)
        imag_cont = to_f32(self._imagination_cont(imag_feat))

        losses, ac_metrics, _ = self.explorer.imagination_loss(imag_feat, imag_action, imag_reward, imag_cont, None)
        metrics.update(ac_metrics)
        return losses, metrics

    def _imagination_cont(self, imag_feat):
        """Per-step continuation probability over an imagined rollout.

        Without the continue head every imagined step is assumed to continue,
        which is what this agent did before the head was reintroduced.
        """
        if self.use_cont_head:
            return self._frozen_cont(imag_feat).mean
        return torch.ones(*imag_feat.shape[:2], 1, dtype=torch.float32, device=imag_feat.device)

    def _imagination_reward(self, imag_feat, imag_stoch, imag_logit, goal):
        """Reward for the imagination rollout, selected by `imag_reward_source`.

        This is the seam the exploration objectives plug into: "goal" is the
        analytic goal reward from `rewards.make_reward`, "head" is the learned
        reward predictor, "temporal" is LEXA's learned steps-to-goal.
        Returns (B*T, T_imag, 1).
        """
        if self.imag_reward_source == "head":
            return self._frozen_reward(imag_feat).mode
        if self.imag_reward_source == "temporal":
            # LEXA's goal-reaching reward: minus the predicted steps to the goal.
            return -self.temporal_distance.distance(imag_stoch, goal)
        reward_input = goals.reward_state(self._goal_spec, stoch=imag_stoch, logit=imag_logit, rssm=self.rssm)
        return self.reward_function(reward_input, goal)

    @torch.no_grad()
    def _imagine(self, start, imag_horizon, goal, actor_critic):
        """Roll out `actor_critic`'s policy in latent space.

        The policy is a parameter so an exploration actor can be rolled out
        through the same frozen world model as the task actor.
        """
        # (B, S, K), (B, D)
        feats = []
        actions = []
        logits = []
        stoch, deter = start
        for _ in range(imag_horizon):
            # (B, F)
            feat = self._frozen_rssm.get_feat(stoch, deter)
            # (B, A)
            action = actor_critic.frozen_policy(feat, goal).rsample()
            # Append feat and its corresponding sampled action at the same time step.
            feats.append(feat)
            actions.append(action)
            stoch, deter, logit = self._frozen_rssm.img_step(stoch, deter, action)
            logits.append(logit)

        # Stack along sequence dim T_imag.
        # (B, T_imag, F), (B, T_imag, A), (B, T_imag, S, K)
        return torch.stack(feats, dim=1), torch.stack(actions, dim=1), torch.stack(logits, dim=1)

    @torch.no_grad()
    def preprocess(self, data):
        if "image" in data:
            data["image"] = to_f32(data["image"]) / 255.0
        return data

    @torch.no_grad()
    def augment_data(self, data):
        data_aug = {k: torch.cat([v, v], axis=0) for k, v in data.items()}
        # (B, T, H, W, C) -> (B, T, C, H, W)
        image = data_aug["image"].permute(0, 1, 4, 2, 3)
        data_aug["image"] = self.random_translate(
            image,
            self.aug_max_delta,
            same_across_time=self.aug_same_across_time,
            bilinear=self.aug_bilinear,
        )
        # (B, T, C, H, W) -> (B, T, H, W, C)
        data_aug["image"] = data_aug["image"].permute(0, 1, 3, 4, 2)
        return data_aug

    @torch.no_grad()
    def ema_proj(self, data):
        with torch.no_grad():
            embed = self._ema_encoder(data)
            proj = self._ema_obs_proj(embed)
        return F.normalize(proj, p=2, dim=-1)

    @torch.no_grad()
    def ema_update(self):
        prototypes = F.normalize(self._prototypes, p=2, dim=-1)
        self._prototypes.data.copy_(prototypes)
        if self._ema_updates % self.ema_update_every == 0:
            mix = self.ema_update_fraction if self._ema_updates > 0 else 1.0
            for s, d in zip(self.encoder.parameters(), self._ema_encoder.parameters()):
                d.data.copy_(mix * s.data + (1 - mix) * d.data)
            for s, d in zip(self.obs_proj.parameters(), self._ema_obs_proj.parameters()):
                d.data.copy_(mix * s.data + (1 - mix) * d.data)
        self._ema_updates += 1

    def sinkhorn(self, scores):
        """Sinkhorn-Knopp normalization.

        Notes
        -----
        Given a score matrix, we iteratively normalize rows and columns in log
        space so that the resulting assignment matrix is approximately doubly
        stochastic.
        """
        shape = scores.shape
        K = shape[0]
        scores = scores.reshape(-1)
        log_Q = F.log_softmax(scores / self.sinkhorn_eps, dim=0)
        log_Q = log_Q.reshape(K, -1)
        N = log_Q.shape[1]
        for _ in range(self.sinkhorn_iters):
            log_row_sums = torch.logsumexp(log_Q, dim=1, keepdim=True)
            log_Q = log_Q - log_row_sums - math.log(K)
            log_col_sums = torch.logsumexp(log_Q, dim=0, keepdim=True)
            log_Q = log_Q - log_col_sums - math.log(N)
        log_Q = log_Q + math.log(N)
        Q = torch.exp(log_Q)
        return Q.reshape(shape)

    def proto_loss(self, post_stoch, post_deter, embed, ema_proj):
        prototypes = F.normalize(self._prototypes, p=2, dim=-1)

        obs_proj = self.obs_proj(embed)
        obs_norm = torch.norm(obs_proj, dim=-1)
        obs_proj = F.normalize(obs_proj, p=2, dim=-1)

        B, T = obs_proj.shape[:2]
        # (B, T, P) -> (B*T, P)
        obs_proj = obs_proj.reshape(B * T, -1)
        obs_scores = torch.matmul(obs_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        obs_scores = obs_scores.reshape(B, T, -1).permute(2, 0, 1)
        obs_scores = obs_scores[:, :, self.warm_up :]
        obs_logits = F.log_softmax(obs_scores / self.temperature, dim=0)
        obs_logits_1, obs_logits_2 = torch.chunk(obs_logits, 2, dim=1)

        # (B, T, P) -> (B*T, P)
        ema_proj = ema_proj.reshape(B * T, -1)
        ema_scores = torch.matmul(ema_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        ema_scores = ema_scores.reshape(B, T, -1).permute(2, 0, 1)
        ema_scores = ema_scores[:, :, self.warm_up :]
        ema_scores_1, ema_scores_2 = torch.chunk(ema_scores, 2, dim=1)

        with torch.no_grad():
            ema_targets_1 = self.sinkhorn(ema_scores_1)
            ema_targets_2 = self.sinkhorn(ema_scores_2)
        ema_targets = torch.cat([ema_targets_1, ema_targets_2], dim=1)

        feat = self.rssm.get_feat(post_stoch, post_deter)
        feat_proj = self.feat_proj(feat)
        feat_norm = torch.norm(feat_proj, dim=-1)
        feat_proj = F.normalize(feat_proj, p=2, dim=-1)

        # (B, T, P) -> (B*T, P)
        feat_proj = feat_proj.reshape(B * T, -1)
        feat_scores = torch.matmul(feat_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        feat_scores = feat_scores.reshape(B, T, -1).permute(2, 0, 1)
        feat_scores = feat_scores[:, :, self.warm_up :]
        feat_logits = F.log_softmax(feat_scores / self.temperature, dim=0)

        swav_loss = -0.5 * torch.mean(torch.sum(ema_targets_2 * obs_logits_1, dim=0)) - 0.5 * torch.mean(
            torch.sum(ema_targets_1 * obs_logits_2, dim=0)
        )
        temp_loss = -torch.mean(torch.sum(ema_targets * feat_logits, dim=0))
        norm_loss = torch.mean(torch.square(obs_norm - 1)) + torch.mean(torch.square(feat_norm - 1))

        return {
            "swav": swav_loss,
            "temp": temp_loss,
            "norm": norm_loss,
        }

    @torch.no_grad()
    def random_translate(self, x, max_delta, same_across_time=False, bilinear=False):
        B, T, C, H, W = x.shape
        x_flat = x.reshape(B * T, C, H, W)
        pad = int(max_delta)

        # Pad
        x_padded = F.pad(x_flat, (pad, pad, pad, pad), "replicate")
        h_padded, w_padded = H + 2 * pad, W + 2 * pad

        # Create base grid
        eps_h = 1.0 / h_padded
        eps_w = 1.0 / w_padded
        arange_h = torch.linspace(-1.0 + eps_h, 1.0 - eps_h, h_padded, device=x.device, dtype=x.dtype)[:H]
        arange_w = torch.linspace(-1.0 + eps_w, 1.0 - eps_w, w_padded, device=x.device, dtype=x.dtype)[:W]
        arange_h = arange_h.unsqueeze(1).repeat(1, W).unsqueeze(2)
        arange_w = arange_w.unsqueeze(0).repeat(H, 1).unsqueeze(2)
        base_grid = torch.cat([arange_w, arange_h], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(B * T, 1, 1, 1)

        # Create shift
        if same_across_time:
            shift = torch.randint(0, 2 * pad + 1, size=(B, 1, 1, 1, 2), device=x.device, dtype=x.dtype)
            shift = shift.repeat(1, T, 1, 1, 1).reshape(B * T, 1, 1, 2)
        else:
            shift = torch.randint(0, 2 * pad + 1, size=(B * T, 1, 1, 2), device=x.device, dtype=x.dtype)

        shift = shift * 2.0 / torch.tensor([w_padded, h_padded], device=x.device, dtype=x.dtype)

        # Apply shift and sample
        grid = base_grid + shift
        mode = "bilinear" if bilinear else "nearest"
        x_translated = F.grid_sample(x_padded, grid, mode=mode, padding_mode="zeros", align_corners=False)

        return x_translated.reshape(B, T, C, H, W)
