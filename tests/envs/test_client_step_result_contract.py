# SPDX-License-Identifier: BSD-3-Clause

"""Typed clients must read reward, done and metadata from where the server puts them.

`serialize_observation` deliberately excludes `reward` and `done` from the
nested observation dict and surfaces them on the envelope, next to `metadata`.
A client that reads them from the observation dict instead sees reward 0.0 and
done False on every step, which silently breaks any training loop or
episode-termination check built on it.

These tests drive each client's `_parse_result` with the output of the real
serializer, so they fail if a client and the wire format ever drift apart
again.
"""

from __future__ import annotations

from openenv.core.env_server.serialization import serialize_observation

# No `importorskip` here on purpose. These clients and their models depend only
# on openenv and pydantic, never on an engine package, so skipping when the
# engine is absent would quietly skip the very regression being guarded.


def test_serializer_keeps_reward_and_done_on_the_envelope():
    """Pin the wire contract the clients are being checked against."""
    from chess_env.models import ChessObservation

    payload = serialize_observation(ChessObservation(done=True, reward=1.0))

    assert payload["reward"] == 1.0
    assert payload["done"] is True
    assert "reward" not in payload["observation"]
    assert "done" not in payload["observation"]


class TestChessClient:
    def parse(self, observation):
        from chess_env.client import ChessEnv

        return ChessEnv._parse_result(None, serialize_observation(observation))

    def test_step_result_carries_reward_and_done(self):
        from chess_env.models import ChessObservation

        result = self.parse(
            ChessObservation(fen="8/8/8/8/8/8/8/K6k w - - 0 1", done=True, reward=1.0)
        )

        assert result.reward == 1.0
        assert result.done is True

    def test_observation_agrees_with_the_step_result(self):
        from chess_env.models import ChessObservation

        result = self.parse(ChessObservation(done=True, reward=-1.0))

        assert result.observation.reward == result.reward
        assert result.observation.done == result.done

    def test_other_observation_fields_still_arrive(self):
        from chess_env.models import ChessObservation

        result = self.parse(
            ChessObservation(
                fen="rn6/8/8/8/8/8/8/K6k b - - 0 1", is_check=True, result="1-0"
            )
        )

        assert result.observation.fen.startswith("rn6")
        assert result.observation.is_check is True
        assert result.observation.result == "1-0"


class TestSumoClient:
    def test_observation_agrees_with_the_step_result(self):
        from sumo_rl_env.client import SumoRLEnv
        from sumo_rl_env.models import SumoObservation

        result = SumoRLEnv._parse_result(
            None, serialize_observation(SumoObservation(done=True, reward=2.5))
        )

        assert result.reward == 2.5
        assert result.done is True
        assert result.observation.reward == 2.5
        assert result.observation.done is True


class TestSophistryClient:
    def test_observation_agrees_with_the_step_result(self):
        from sophistry_bench_sprint_env.client import SophistryBenchSprintEnv
        from sophistry_bench_sprint_env.models import AdvocacyObservation

        result = SophistryBenchSprintEnv._parse_result(
            None, serialize_observation(AdvocacyObservation(done=True, reward=0.75))
        )

        assert result.reward == 0.75
        assert result.done is True
        assert result.observation.reward == 0.75
        assert result.observation.done is True

    def test_step_result_keeps_metadata(self):
        from sophistry_bench_sprint_env.client import SophistryBenchSprintEnv
        from sophistry_bench_sprint_env.models import AdvocacyObservation

        observation = AdvocacyObservation(done=True, reward=0.75, metadata={"step": 1})
        result = SophistryBenchSprintEnv._parse_result(
            None, serialize_observation(observation)
        )

        assert result.metadata == {"step": 1}
        assert result.observation.metadata == {"step": 1}


class TestSQLOptimClient:
    def parse(self, **fields):
        from sql_optim_env.client import SQLOptimEnv
        from sql_optim_env.models import SQLOptimObservation

        observation = SQLOptimObservation(
            task_id="task_1_basic_antipatterns",
            task_name="Basic anti-patterns",
            task_description="Rewrite the query.",
            sql_query="SELECT * FROM orders",
            schema_info="",
            dialect="duckdb",
            difficulty="easy",
            step_count=1,
            max_steps=3,
            issues_found_so_far=[],
            **fields,
        )
        return SQLOptimEnv._parse_result(None, serialize_observation(observation))

    def test_observation_agrees_with_the_step_result(self):
        result = self.parse(done=True, reward=0.75)

        assert result.reward == 0.75
        assert result.done is True
        assert result.observation.reward == 0.75
        assert result.observation.done is True

    def test_reset_leaves_reward_unscored(self):
        """`reset` carries no reward yet, and must not be coerced to 0.0."""
        result = self.parse()

        assert result.reward is None
        assert result.done is False
        assert result.observation.reward is None
        assert result.observation.done is False

    def test_other_observation_fields_still_arrive(self):
        result = self.parse(done=True, reward=0.5)

        assert result.observation.task_id == "task_1_basic_antipatterns"
        assert result.observation.sql_query == "SELECT * FROM orders"
        assert result.observation.max_steps == 3


class TestGridWorldClient:
    def test_step_result_carries_reward_and_done(self):
        from grid_world_env.client import GridWorldEnv
        from grid_world_env.models import GridWorldObservation

        payload = serialize_observation(
            GridWorldObservation(x=4, y=4, done=True, reward=1.0)
        )
        result = GridWorldEnv._parse_result(None, payload)

        assert result.reward == 1.0
        assert result.done is True
        assert (result.observation.x, result.observation.y) == (4, 4)

    def test_observation_and_metadata_agree_with_the_step_result(self):
        from grid_world_env.client import GridWorldEnv
        from grid_world_env.models import GridWorldObservation

        payload = serialize_observation(
            GridWorldObservation(
                x=4, y=4, done=True, reward=1.0, metadata={"goal": True}
            )
        )
        result = GridWorldEnv._parse_result(None, payload)

        assert result.metadata == {"goal": True}
        assert result.observation.reward == 1.0
        assert result.observation.done is True


class TestCalendarClient:
    def test_step_result_keeps_metadata(self):
        from calendar_env.client import CalendarEnv

        payload = {
            "observation": {"success": True, "tool_result": {"ok": True}},
            "reward": 0.5,
            "done": False,
            "metadata": {"tool": "create_event"},
        }
        result = CalendarEnv._parse_step_result(None, payload)

        assert result.reward == 0.5
        assert result.metadata == {"tool": "create_event"}


class TestCarlaClient:
    def test_observation_agrees_with_the_step_result(self):
        from carla_env.client import CarlaEnv
        from carla_env.models import CarlaObservation

        observation = CarlaObservation(done=True, reward=1.0, metadata={"step": 1})
        result = CarlaEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestCodingClient:
    def test_observation_agrees_with_the_step_result(self):
        from coding_env.client import CodingEnv
        from coding_env.models import CodeObservation

        observation = CodeObservation(
            done=True, reward=0.5, metadata={"last_code": "x = 2 + 2"}
        )
        result = CodingEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 0.5
        assert result.done is True
        assert result.metadata == {"last_code": "x = 2 + 2"}
        assert result.observation.reward == 0.5
        assert result.observation.done is True
        assert result.observation.metadata == {"last_code": "x = 2 + 2"}


class TestGitClient:
    def test_observation_agrees_with_the_step_result(self):
        from git_env.client import GitEnv
        from git_env.models import GitObservation

        observation = GitObservation(done=True, reward=1.0, metadata={"step": 1})
        result = GitEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestDIPGClient:
    def test_observation_agrees_with_the_step_result(self):
        from dipg_safety_env.client import DIPGSafetyEnv
        from dipg_safety_env.models import DIPGObservation

        observation = DIPGObservation(done=True, reward=-5.0, metadata={"step": 1})
        result = DIPGSafetyEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == -5.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == -5.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestAWMClient:
    def parse(self, observation):
        from agent_world_model_env.client import AWMEnv

        return AWMEnv._parse_result(None, serialize_observation(observation))

    def test_observation_agrees_with_the_step_result(self):
        from agent_world_model_env.models import AWMObservation

        result = self.parse(
            AWMObservation(
                reward_type="complete", done=True, reward=1.0, metadata={"step": 1}
            )
        )

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}

    def test_list_tools_observation_agrees_with_the_step_result(self):
        from agent_world_model_env.models import AWMListToolsObservation

        result = self.parse(
            AWMListToolsObservation(
                tools=[], done=True, reward=0.0, metadata={"step": 1}
            )
        )

        assert isinstance(result.observation, AWMListToolsObservation)
        assert result.reward == 0.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 0.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestWebSearchClient:
    def test_observation_agrees_with_the_step_result(self):
        from websearch_env.client import WebSearchEnv
        from websearch_env.models import WebSearchObservation

        observation = WebSearchObservation(
            content="", web_contents=[], done=True, reward=1.0, metadata={"step": 1}
        )
        result = WebSearchEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestWildfireClient:
    def test_observation_agrees_with_the_step_result(self):
        from wildfire_env.client import WildfireEnv
        from wildfire_env.models import WildfireObservation

        observation = WildfireObservation(
            grid=[0],
            width=1,
            height=1,
            step=1,
            wind_dir="N",
            humidity=0.5,
            burning_count=0,
            burned_count=1,
            done=True,
            reward=1.0,
            metadata={"step": 1},
        )
        result = WildfireEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestHeliumBrowserClient:
    def test_observation_agrees_with_the_step_result(self):
        from helium_browser_env.client import BrowserClient
        from helium_browser_env.models import BrowserObservation

        observation = BrowserObservation(
            screenshot="",
            url="about:blank",
            done=True,
            reward=1.0,
            metadata={"step": 1},
        )
        result = BrowserClient._parse_result(None, serialize_observation(observation))

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestJuliaClient:
    def test_observation_agrees_with_the_step_result(self):
        from julia_env.client import JuliaEnv
        from julia_env.models import JuliaObservation

        observation = JuliaObservation(done=True, reward=1.0, metadata={"step": 1})
        result = JuliaEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 1.0
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 1.0
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}


class TestPelicanSvgClient:
    def test_observation_agrees_with_the_step_result(self):
        from pelican_svg_env.client import PelicanSvgEnv
        from pelican_svg_env.models import PelicanSvgObservation

        observation = PelicanSvgObservation(done=True, reward=0.5, metadata={"step": 1})
        result = PelicanSvgEnv._parse_result(None, serialize_observation(observation))

        assert result.reward == 0.5
        assert result.done is True
        assert result.metadata == {"step": 1}
        assert result.observation.reward == 0.5
        assert result.observation.done is True
        assert result.observation.metadata == {"step": 1}
