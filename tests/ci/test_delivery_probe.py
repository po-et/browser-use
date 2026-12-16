import pytest
from conftest import script
from pydantic import BaseModel
from pydantic_ai.models.function import FunctionModel
from browser_use import Agent, Browser

class Authors(BaseModel):
    authors: list[str]

@pytest.mark.parametrize("case", ["recover", "present", "repeat", "last", "nullable", "false", "zero", "text_repair"])
async def test_public_delivery(chrome, tmp_path, case):
    read = ("python", {"code": "new_tab('data:text/html,<title>Albert Einstein</title>'); wait_for_load(); x = {'authors': [page_info()['title']]}; print(x)"})
    real = Authors(authors=["Albert Einstein"])
    empty = '{"authors":[]}'
    deliver = ("finish_from_repl", {"expression": "json.dumps(x)", "success": True})
    cases = {
        "recover": (Authors, [read, empty, deliver], real, 2),
        "present": (Authors, [read, real.model_dump_json()], real, 2),
        "repeat": (Authors, [read, empty, empty], Authors(authors=[]), 2),
        "last": (Authors, [read, 'not-json', empty], Authors(authors=[]), 2),
        "nullable": (Authors | None, [read, 'null', 'null'], None, 2),
        "false": (bool, [read, 'false'], False, 2),
        "zero": (int, [read, '0'], 0, 2),
        "text_repair": (Authors, [read, empty, empty, deliver], real, 6),
    }
    schema, responses, expected, budget = cases[case]
    scripted, seen = script(*responses)
    model = FunctionModel(scripted.function, profile={"supports_forced_tool_choice": False})
    browser = Browser(cdp_url=chrome["http"])
    result = await Agent("Read the author's name from the page title", model, browser=browser, workspace=tmp_path,
                         output_model_schema=schema, judge=False).run(max_steps=budget)
    print("DELIVERY_PROBE", case, result.status, len(seen), repr(result.structured_output), flush=True)
    assert result.status == "completed", result.errors()
    assert "Albert Einstein" in str(seen[1][-1])
    assert result.structured_output == expected and type(result.structured_output) is type(expected)
    assert len(seen) == len(responses)
    if case in {"recover", "text_repair", "nullable", "repeat"}:
        assert "placeholder" in str(seen[-1][-1])
    if case == "last":
        assert "does not match the result schema" in str(seen[-1][-1])
