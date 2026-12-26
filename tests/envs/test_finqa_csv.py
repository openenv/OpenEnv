"""Exercise FinQA's CSV loader without downloading the benchmark."""

import pytest


def test_numeric_answer_and_question_id_keep_their_csv_text(tmp_path):
    pytest.importorskip("pandas")
    from finqa_env.server.finqa_environment import FinQAEnvironment
    from openenv.core.env_server.mcp_types import CallToolAction

    questions = tmp_path / "benchmark_questions"
    questions.mkdir()
    (questions / "finqa.csv").write_text(
        "id,user_query,company,question,answer\n"
        "0007,What was revenue?,acme,Revenue,12.50\n"
    )

    env = FinQAEnvironment(data_path=str(tmp_path))
    env.reset()
    assert env.state.question_id == "0007"
    assert env.state.ground_truth == "12.50"

    result = env.step(
        CallToolAction(tool_name="submit_answer", arguments={"answer": "12.5"})
    )
    assert result.done
    assert result.reward == 1.0
