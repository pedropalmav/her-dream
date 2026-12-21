"""Tests for `Dreamer.update` / `_cal_grad` — the full optimization step.

These drive a real (tiny) `Dreamer` for one optimization step against a
`StubReplayBuffer`, covering:
- every representation-loss branch (r2dreamer / dreamer / infonce / dreamerpro),
- the special training modes (mission_text, wm_only, freeze_wm, train_text_only),
- every `goal_type` (which selects the reward input and, for log_prob, the
  threshold one-hot concatenation),
- the `log_grads` logging path,
- both `random_translate` branches used by dreamerpro augmentation,
- and the unknown-`rep_loss` NotImplementedError.

Losses are intentionally *not* asserted finite: under fp16 autocast the barlow
loss can be NaN, in which case GradScaler simply skips the optimizer step. We
assert the returned metrics structure and the replay write-back instead.
"""

import pytest
import torch

from her_dream.dreamer import Dreamer
from tests.dreamer.conftest import StubReplayBuffer, VariedReplayBuffer, make_real_dreamer


def _run_once(agent, goal_shape, mission=False):
    buf = StubReplayBuffer(goal_shape, mission=mission, act_dim=agent.act_dim)
    metrics = agent.update(buf)
    return metrics, buf


class TestRepLossModes:
    @pytest.mark.parametrize("rep_loss", ["r2dreamer", "dreamer", "infonce", "dreamerpro"])
    def test_update_runs_and_returns_metrics(self, rep_loss):
        agent, gs = make_real_dreamer(model__rep_loss=rep_loss)
        metrics, _ = _run_once(agent, gs)
        assert "opt/loss" in metrics
        assert "loss/dyn" in metrics
        assert "loss/rep" in metrics

    def test_rep_specific_loss_key_present(self):
        # Each rep loss contributes its own named loss term.
        for rep_loss, key in [
            ("r2dreamer", "loss/barlow"),
            ("infonce", "loss/infonce"),
        ]:
            agent, gs = make_real_dreamer(model__rep_loss=rep_loss)
            metrics, _ = _run_once(agent, gs)
            assert key in metrics

    def test_dreamer_recon_losses_present(self):
        agent, gs = make_real_dreamer(model__rep_loss="dreamer")
        metrics, _ = _run_once(agent, gs)
        # decoder outputs each become a loss term keyed by the obs name.
        assert any(k.startswith("loss/") and k.split("/", 1)[1] in agent.decoder.all_keys for k in metrics)

    def test_dreamerpro_swav_temp_norm_present(self):
        agent, gs = make_real_dreamer(model__rep_loss="dreamerpro")
        metrics, _ = _run_once(agent, gs)
        for key in ("loss/swav", "loss/temp", "loss/norm"):
            assert key in metrics

    def test_unknown_rep_loss_raises(self):
        # __init__ tolerates an unknown rep_loss (no aux module), but _cal_grad
        # falls through to `raise NotImplementedError`.
        agent, gs = make_real_dreamer(model__rep_loss="foobar")
        with pytest.raises(NotImplementedError):
            _run_once(agent, gs)


class TestWriteBack:
    def test_replay_update_called_with_detached_latents(self, default_dreamer, default_buffer):
        default_dreamer.update(default_buffer)
        assert len(default_buffer.update_calls) == 1
        _, stoch, deter = default_buffer.update_calls[0]
        assert not stoch.requires_grad
        assert not deter.requires_grad


class TestTrainingModes:
    def test_mission_text_adds_text_kl(self):
        agent, gs = make_real_dreamer(mission_text=True)
        metrics, _ = _run_once(agent, gs, mission=True)
        assert "loss/text_kl" in metrics

    def test_wm_only_skips_actor_critic(self):
        # wm_only returns before the imagination rollout: no policy/value losses.
        agent, gs = make_real_dreamer(wm_only=True)
        metrics, _ = _run_once(agent, gs)
        assert "loss/policy" not in metrics
        assert "loss/value" not in metrics
        assert "loss/dyn" in metrics

    def test_freeze_wm_skips_wm_losses_but_trains_actor_critic(self):
        agent, gs = make_real_dreamer(freeze_wm=True)
        metrics, _ = _run_once(agent, gs)
        # WM/KL losses are skipped; actor-critic still runs.
        assert "loss/dyn" not in metrics
        assert "loss/policy" in metrics
        assert "loss/repval" in metrics

    def test_train_text_only_only_text_kl(self):
        agent, gs = make_real_dreamer(train_text_only=True, mission_text=True)
        metrics, _ = _run_once(agent, gs, mission=True)
        assert "loss/text_kl" in metrics
        assert "loss/policy" not in metrics
        assert "loss/dyn" not in metrics


class TestHeads:
    """The optional reward / continue heads and the imagination reward source."""

    def test_no_head_losses_by_default(self):
        agent, gs = make_real_dreamer()
        metrics, _ = _run_once(agent, gs)
        assert "loss/rew" not in metrics
        assert "loss/con" not in metrics

    def test_head_losses_present_when_enabled(self):
        agent, gs = make_real_dreamer(model__use_reward_head=True, model__use_cont_head=True)
        metrics, _ = _run_once(agent, gs)
        assert "loss/rew" in metrics
        assert "loss/con" in metrics

    @pytest.mark.parametrize("flag,key", [("model__use_reward_head", "loss/rew"), ("model__use_cont_head", "loss/con")])
    def test_each_head_contributes_only_its_own_loss(self, flag, key):
        agent, gs = make_real_dreamer(**{flag: True})
        metrics, _ = _run_once(agent, gs)
        assert key in metrics
        assert {"loss/rew", "loss/con"} & set(metrics) == {key}

    def test_head_losses_trained_under_wm_only(self):
        agent, gs = make_real_dreamer(wm_only=True, model__use_reward_head=True, model__use_cont_head=True)
        metrics, _ = _run_once(agent, gs)
        assert "loss/rew" in metrics
        assert "loss/con" in metrics
        assert "loss/policy" not in metrics

    def test_head_losses_skipped_under_freeze_wm(self):
        agent, gs = make_real_dreamer(freeze_wm=True, model__use_reward_head=True, model__use_cont_head=True)
        metrics, _ = _run_once(agent, gs)
        assert "loss/rew" not in metrics
        assert "loss/con" not in metrics
        assert "loss/policy" in metrics

    def test_head_losses_skipped_under_train_text_only(self):
        agent, gs = make_real_dreamer(
            train_text_only=True,
            mission_text=True,
            model__use_reward_head=True,
            model__use_cont_head=True,
        )
        metrics, _ = _run_once(agent, gs, mission=True)
        assert "loss/rew" not in metrics
        assert "loss/con" not in metrics

    def test_cont_metric_is_pinned_to_one_without_the_head(self):
        agent, gs = make_real_dreamer()
        metrics, _ = _run_once(agent, gs)
        assert metrics["con"].item() == 1.0

    def test_cont_head_unpins_the_continuation_metric(self):
        # The head makes imag_cont a learned probability instead of a constant 1,
        # which is what feeds `weight = cumprod(imag_cont * disc)`.
        agent, gs = make_real_dreamer(model__use_cont_head=True)
        metrics, _ = _run_once(agent, gs)
        assert metrics["con"].item() != 1.0

    def test_goal_reward_source_is_the_default(self):
        # goal_type="full" needs all S groups to match; an imagined z essentially
        # never does, so the analytic reward is -1 everywhere.
        agent, gs = make_real_dreamer(model__use_reward_head=True)
        metrics, _ = _run_once(agent, gs)
        assert metrics["rew"].item() == pytest.approx(-1.0)

    def test_head_reward_source_drives_imagination(self):
        # Same agent, only the source switched: a fresh reward head predicts 0
        # (config.reward.outscale=0 zeroes the output layer), so the imagined
        # reward is 0 rather than the analytic -1.
        agent, gs = make_real_dreamer(model__use_reward_head=True, model__imag_reward_source="head")
        metrics, _ = _run_once(agent, gs)
        assert "loss/policy" in metrics
        assert metrics["rew"].item() == pytest.approx(0.0)


class TestGoalTypes:
    @pytest.mark.parametrize("goal_type", ["full", "first_row", "row_by_row", "argmax_full", "log_prob", "prob"])
    def test_update_runs_for_each_goal_type(self, goal_type):
        agent, gs = make_real_dreamer(goal_type=goal_type)
        metrics, _ = _run_once(agent, gs)
        assert "opt/loss" in metrics
        assert "loss/policy" in metrics


class TestLogGrads:
    def test_log_grads_adds_grad_and_update_metrics(self):
        agent, gs = make_real_dreamer(model__log_grads=True)
        metrics, _ = _run_once(agent, gs)
        for key in ("opt/grad_norm", "opt/grad_rms", "opt/param_rms", "opt/update_rms"):
            assert key in metrics


class TestDreamerProAugmentation:
    @pytest.mark.parametrize("same_across_time", [True, False])
    @pytest.mark.parametrize("bilinear", [True, False])
    def test_augmentation_variants_run(self, same_across_time, bilinear):
        # Covers both branches of random_translate (shift shape, sampling mode).
        agent, gs = make_real_dreamer(
            model__rep_loss="dreamerpro",
            **{
                "model.dreamer_pro.aug.same_across_time": same_across_time,
                "model.dreamer_pro.aug.bilinear": bilinear,
            },
        )
        metrics, _ = _run_once(agent, gs)
        assert "loss/swav" in metrics


class TestOptimizerMetrics:
    def test_reports_lr_and_grad_scale(self, default_dreamer, default_buffer):
        metrics = default_dreamer.update(default_buffer)
        assert "opt/lr" in metrics
        assert "opt/lr_last" in metrics
        assert "opt/grad_scale" in metrics

    def test_scheduler_advances_across_updates(self, default_dreamer, default_buffer):
        first = default_dreamer.update(default_buffer)["opt/lr_last"]
        second = default_dreamer.update(default_buffer)["opt/lr_last"]
        # warmup=1000 by default, so lr strictly increases early on.
        assert second > first

    def test_no_warmup_keeps_constant_lr(self):
        # warmup=0 (falsy) takes the lr_lambda `return 1.0` branch: flat lr.
        agent, gs = make_real_dreamer(model__warmup=0)
        buf = StubReplayBuffer(gs, act_dim=agent.act_dim)
        first = agent.update(buf)["opt/lr_last"]
        second = agent.update(buf)["opt/lr_last"]
        assert first == second


class TestPlan2Explore:
    """A pretraining step trains the WM, the ensemble and the explorer only."""

    @staticmethod
    def _step(**overrides):
        agent, goal_shape = make_real_dreamer(plan2explore=True, **overrides)
        return agent, agent.update(StubReplayBuffer(goal_shape))

    def test_reports_the_exploration_losses(self):
        _, metrics = self._step()
        assert {"loss/disag", "loss/explore_policy", "loss/explore_value"} <= set(metrics)

    def test_does_not_report_the_task_losses(self):
        _, metrics = self._step()
        assert not {"loss/policy", "loss/value", "loss/repval"} & set(metrics)

    def test_reports_the_raw_disagreement(self):
        _, metrics = self._step()
        assert torch.isfinite(torch.as_tensor(float(metrics["disag_raw"])))

    def test_the_explorer_reward_is_the_disagreement(self):
        # intr_scale defaults to 1.0 and log is off, so they coincide.
        _, metrics = self._step()
        assert float(metrics["explore_rew"]) == pytest.approx(float(metrics["disag_raw"]), rel=1e-4)

    def test_the_world_model_still_trains(self):
        _, metrics = self._step()
        assert {"loss/dyn", "loss/rep"} <= set(metrics)

    def test_the_task_actor_critic_does_not_move(self):
        agent, goal_shape = make_real_dreamer(plan2explore=True)
        buf = StubReplayBuffer(goal_shape)
        before = [p.detach().clone() for p in agent.ac.parameters()]
        for _ in range(3):
            agent.update(buf)
        assert all(torch.equal(b, p.detach()) for b, p in zip(before, agent.ac.parameters()))

    def test_the_explorer_slow_target_tracks_its_critic(self):
        # It bootstraps off this; leaving it at init would be silently wrong.
        agent, goal_shape = make_real_dreamer(plan2explore=True)
        with torch.no_grad():
            for p in agent.explorer.value.parameters():
                p.add_(1.0)
        before = [p.detach().clone() for p in agent.explorer._slow_value.parameters()]
        agent.update(StubReplayBuffer(goal_shape))
        moved = any(not torch.equal(b, p.detach()) for b, p in zip(before, agent.explorer._slow_value.parameters()))
        assert moved

    @pytest.mark.parametrize("target", ["stoch", "logit", "prob", "deter", "feat"])
    def test_runs_with_every_ensemble_target(self, target):
        _, metrics = self._step(model__disag__target=target)
        assert torch.isfinite(torch.as_tensor(float(metrics["loss/disag"])))

    def test_runs_with_the_continue_head(self):
        _, metrics = self._step(model__use_cont_head=True)
        assert {"loss/con", "loss/explore_policy"} <= set(metrics)


class TestLexaUpdate:
    """One LEXA step trains the world model, both policies and both predictors."""

    @staticmethod
    def _step(**overrides):
        agent, goal_shape = make_real_dreamer(lexa=True, model__imag_reward_source="temporal", **overrides)
        return agent, agent.update(StubReplayBuffer(goal_shape))

    def test_reports_both_policies(self):
        _, metrics = self._step()
        assert {"loss/policy", "loss/value", "loss/explore_policy", "loss/explore_value"} <= set(metrics)

    def test_reports_both_predictors(self):
        _, metrics = self._step()
        assert {"loss/disag", "loss/temporal"} <= set(metrics)

    def test_skips_the_replay_value_loss(self):
        # LEXA trains the achiever purely in imagination; repval is fed the
        # analytic goal reward, which is not the objective here.
        _, metrics = self._step()
        assert "loss/repval" not in metrics

    def test_the_achiever_reward_comes_from_the_distance_not_the_goal_match(self):
        # goal_type=full scores an exact 32-group z match, so its analytic reward
        # is -1 almost surely. The temporal reward is a learned continuous value.
        agent, goal_shape = make_real_dreamer(lexa=True)
        analytic = agent.update(StubReplayBuffer(goal_shape))
        assert float(analytic["rew"]) == pytest.approx(-1.0)

        _, temporal = self._step()
        assert float(temporal["rew"]) != pytest.approx(-1.0)
        assert torch.isfinite(torch.as_tensor(float(temporal["rew"])))

    def test_the_explorer_reward_is_still_the_disagreement(self):
        _, metrics = self._step()
        assert float(metrics["explore_rew"]) == pytest.approx(float(metrics["disag_raw"]), rel=1e-4)

    def test_every_component_trains(self):
        agent, goal_shape = make_real_dreamer(lexa=True, model__imag_reward_source="temporal")
        buf = VariedReplayBuffer(goal_shape)
        parts = {
            "achiever": agent.ac,
            "explorer": agent.explorer,
            "ensemble": agent.disag,
            "distance": agent.temporal_distance,
        }
        before = {n: [p.detach().clone() for p in m.parameters()] for n, m in parts.items()}
        for _ in range(25):
            agent.update(buf)
        for name, snapshot in before.items():
            moved = any(not torch.equal(b, p.detach()) for b, p in zip(snapshot, parts[name].parameters()))
            assert moved, f"{name} never updated"

    def test_temporal_reward_works_without_lexa(self):
        # The reward source is orthogonal to the training structure.
        agent, goal_shape = make_real_dreamer(model__imag_reward_source="temporal")
        metrics = agent.update(StubReplayBuffer(goal_shape))
        assert {"loss/temporal", "loss/policy", "loss/repval"} <= set(metrics)


class TestTerminalPenalty:
    """`terminal_penalty`: a one-off cost on reaching a terminal state (PED-54)."""

    @staticmethod
    def _capture(agent, name):
        """Record the arguments `agent.ac.<name>` is called with."""
        calls = []
        original = getattr(agent.ac, name)

        def spy(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        setattr(agent.ac, name, spy)
        return calls

    def test_disabled_by_default(self):
        agent, _ = make_real_dreamer(model__use_cont_head=True)
        reward = torch.randn(2, 3, 1)
        assert agent._penalize_terminal(reward, torch.ones_like(reward)) is reward

    def test_needs_the_cont_head(self):
        with pytest.raises(ValueError, match="use_cont_head"):
            make_real_dreamer(terminal_penalty=10.0)

    def test_imagined_reward_is_charged_by_predicted_termination(self):
        # goal_type="full" never matches an imagined z, so the base reward is -1.
        agent, gs = make_real_dreamer(model__use_cont_head=True, terminal_penalty=10.0)
        calls = self._capture(agent, "imagination_loss")
        _run_once(agent, gs)
        _, _, reward, cont, _ = calls[0]
        torch.testing.assert_close(reward, -1.0 - 10.0 * (1.0 - cont))

    def test_replay_reward_is_charged_on_terminal_steps_only(self):
        agent, gs = make_real_dreamer(model__use_cont_head=True, terminal_penalty=10.0)
        calls = self._capture(agent, "replay_value_loss")
        buffer = StubReplayBuffer(gs)
        data, index, initial = buffer.sample()
        data["is_terminal"][0, -1] = 1.0
        buffer.sample = lambda: (data, index, initial)
        agent.update(buffer)
        term, reward = calls[0][3], calls[0][4]
        assert term.sum() == 1
        torch.testing.assert_close(reward, -10.0 * term)

    def test_explorer_is_not_charged(self):
        agent, gs = make_real_dreamer(
            lexa=True, model__imag_reward_source="temporal", model__use_cont_head=True, terminal_penalty=1000.0
        )
        metrics, _ = _run_once(agent, gs)
        assert metrics["explore_rew"].item() >= 0
        assert metrics["rew"].item() < -10

    @pytest.mark.parametrize(
        "offset,penalty,dying_wins",
        [(0.0, 0.0, True), (1.0, 0.0, False), (0.0, 333.0, False)],
    )
    def test_which_schemes_make_dying_worth_more_than_surviving(self, offset, penalty, dying_wins):
        """The failure and both fixes, through the real lambda return: at the worst
        temporal reward (d = 1), step into lava versus survive forever."""
        agent, _ = make_real_dreamer(model__use_cont_head=True, reward_offset=offset, terminal_penalty=penalty)
        disc = 1 - 1 / 333
        step = offset - 1.0
        shape = (1, 3, 1)

        def first_return(term):
            reward = agent._penalize_terminal(torch.full(shape, step), term)
            value = torch.full(shape, step / (1 - disc))  # surviving forever
            return agent.ac.lambda_return(torch.zeros(shape), term, reward, value, value, disc, 0.95)[0, 0, 0].item()

        dead = torch.zeros(shape)
        dead[:, 1:] = 1.0
        # offset=1 at d=1 is worth exactly 0 either way, so dying must not be *better*.
        assert (first_return(dead) > first_return(torch.zeros(shape)) + 1e-3) is dying_wins


class TestTemporalRewardOffset:
    def test_offset_reaches_the_temporal_reward(self):
        """It used to skip `make_reward`, where the offset lives, and stay negative."""
        agent, _ = make_real_dreamer(model__imag_reward_source="temporal", reward_offset=1.0)
        stoch, goal = torch.rand(2, 3, 8, 8), torch.rand(2, 8, 8)
        reward = agent._imagination_reward(None, stoch, None, goal)
        torch.testing.assert_close(reward, 1.0 - agent.temporal_distance.distance(stoch, goal))


class TestContMetrics:
    def test_splits_the_prediction_by_the_real_flag(self):
        pred = torch.tensor([[[0.9], [0.7], [0.1]]])
        cont = torch.tensor([[[1.0], [1.0], [0.0]]])
        metrics = Dreamer._cont_metrics(pred, cont)
        assert metrics["con_on_live"].item() == pytest.approx(0.8)
        assert metrics["con_on_terminal"].item() == pytest.approx(0.1)

    def test_logged_with_the_head(self):
        agent, gs = make_real_dreamer(model__use_cont_head=True)
        metrics, _ = _run_once(agent, gs)
        assert {"con_on_terminal", "con_on_live"} <= set(metrics)
