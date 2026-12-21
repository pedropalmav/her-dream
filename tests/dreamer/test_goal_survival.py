"""Tests for the survival filter on imagined goals (`model.goal_min_survival`).

The continue head is replaced by a scripted one, so each test decides which
rollouts "die" and checks that those goals are imagined again.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.dreamer.conftest import RK, RS, make_default_obs, make_real_dreamer

N = 2


def make_agent(min_survival=0.9, horizon=2, rollouts=3, **overrides):
    return make_real_dreamer(
        lexa=True,
        model__imag_reward_source="temporal",
        model__use_cont_head=True,
        model__goal_min_survival=min_survival,
        model__goal_imag_horizon=horizon,
        model__explore_goal__num_rollouts=rollouts,
        **overrides,
    )


def first_obs(goal_shape):
    obs = make_default_obs(B=N, goal_shape=goal_shape)
    obs["is_first"] = torch.ones(N, dtype=torch.bool)
    return obs


def script_cont(agent, *steps):
    """Make the continue head return `steps[i]` on its i-th call, then 1s. Returns the batch sizes seen."""
    sizes = []

    def cont(feat):
        i = len(sizes)
        sizes.append(feat.shape[0])
        probs = torch.tensor(steps[i]) if i < len(steps) else torch.ones(feat.shape[0])
        return SimpleNamespace(mean=probs.unsqueeze(-1))

    agent._frozen_cont.forward = cont
    return sizes


def record_final_stoch(monkeypatch, agent):
    out = []
    real = agent._frozen_rssm.img_step

    def spy(*args):
        out.append(real(*args))
        return out[-1]

    monkeypatch.setattr(agent._frozen_rssm, "img_step", spy)
    return out


class TestImagineGoal:
    def test_only_the_dead_env_is_imagined_again(self, monkeypatch):
        agent, goal_shape = make_agent()
        # Env 1 dies on the first step and looks alive again on the last one.
        sizes = script_cont(agent, [1.0, 0.1], [1.0, 1.0])
        steps = record_final_stoch(monkeypatch, agent)
        goal, metrics = agent.imagine_goal(first_obs(goal_shape))
        assert sizes == [2, 2, 1, 1]
        torch.testing.assert_close(goal[0], steps[1][0][0])
        torch.testing.assert_close(goal[1], steps[3][0][0])
        assert metrics["rejected"] == 0.5 and metrics["unsafe"] == 0 and metrics["survival"] == 1

    def test_falls_back_to_the_safest_attempt(self, monkeypatch):
        agent, goal_shape = make_agent(horizon=1, model__goal_max_resamples=2)
        sizes = script_cont(agent, [0.1, 0.1], [0.5, 0.0], [0.2, 0.3])
        steps = record_final_stoch(monkeypatch, agent)
        goal, metrics = agent.imagine_goal(first_obs(goal_shape))
        assert sizes == [2, 2, 2]
        torch.testing.assert_close(goal[0], steps[1][0][0])
        torch.testing.assert_close(goal[1], steps[2][0][1])
        assert metrics["unsafe"] == 1 and metrics["survival"].item() == pytest.approx(0.4)

    def test_survival_is_the_product_over_the_rollout(self):
        agent, goal_shape = make_agent(min_survival=0.0)
        script_cont(agent, [0.5, 1.0], [0.5, 1.0])
        _, metrics = agent.imagine_goal(first_obs(goal_shape))
        assert metrics["survival"].item() == pytest.approx((0.25 + 1.0) / 2)

    def test_off_never_regenerates(self):
        agent, goal_shape = make_agent(min_survival=0.0)
        sizes = script_cont(agent, [0.0, 0.0], [0.0, 0.0])
        agent.imagine_goal(first_obs(goal_shape))
        assert sizes == [2, 2]


class TestExploreGoal:
    def test_best_scoring_rollout_loses_if_it_dies(self, monkeypatch):
        agent, goal_shape = make_agent(horizon=1)
        sizes = script_cont(agent, [0.1, 1.0, 1.0, 1.0, 1.0, 1.0])
        steps = record_final_stoch(monkeypatch, agent)
        agent._peg_score = lambda feat: torch.tensor([9.0, 1.0, 2.0, 3.0, 1.0, 2.0])
        goal, metrics = agent.explore_goal(first_obs(goal_shape))
        final = steps[0][0].reshape(N, 3, RS, RK)
        torch.testing.assert_close(goal[0], final[0, 2])
        torch.testing.assert_close(goal[1], final[1, 0])
        assert sizes == [6] and metrics["rejected"] == 0

    def test_rolls_a_new_batch_when_none_survives(self, monkeypatch):
        agent, goal_shape = make_agent(horizon=1)
        sizes = script_cont(agent, [0.1, 0.2, 0.3, 1.0, 1.0, 1.0])
        steps = record_final_stoch(monkeypatch, agent)
        agent._peg_score = lambda feat: torch.arange(feat.shape[0], dtype=torch.float32)
        goal, metrics = agent.explore_goal(first_obs(goal_shape))
        assert sizes == [6, 3]
        torch.testing.assert_close(goal[0], steps[1][0][2])
        assert metrics["rejected"] == 0.5 and metrics["unsafe"] == 0


class TestConfig:
    def test_requires_the_continue_head(self):
        with pytest.raises(ValueError, match="use_cont_head"):
            make_real_dreamer(model__goal_min_survival=0.9)

    @pytest.mark.parametrize("value", [-0.1, 1.0])
    def test_rejects_out_of_range_thresholds(self, value):
        with pytest.raises(ValueError, match="goal_min_survival"):
            make_agent(min_survival=value)

    def test_off_by_default_and_no_metrics_without_the_head(self):
        agent, goal_shape = make_real_dreamer()
        assert agent.goal_min_survival == 0
        _, metrics = agent.imagine_goal(first_obs(goal_shape))
        assert metrics == {}
