from pip_code.agent.prompt import build_system_prompt


def test_prompt_requires_dedicated_file_tools():
    prompt = build_system_prompt()
    assert "write_file/edit_file" in prompt
    assert "shell redirection" in prompt


def test_prompt_includes_project_context():
    prompt = build_system_prompt(pip_md_content="rule one")
    assert "rule one" in prompt
