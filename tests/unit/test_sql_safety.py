import pytest

from app.services.sql_service import _parse_json_payload, is_select_only


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM clusters",
        "select count(*) from incidents where severity='P1';",
        "WITH x AS (select 1) select * from x",
        "select created_at, last_restart from pods",
    ],
)
def test_allows_read_only(sql):
    assert is_select_only(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DELETE FROM pods",
        "select 1; drop table users",
        "select pg_sleep(10)",
        "select * into t from pods",
        "update pods set status='x'",
    ],
)
def test_blocks_everything_else(sql):
    assert not is_select_only(sql)


def test_parse_json_payload_handles_fences_and_chatter():
    assert _parse_json_payload('```json\n{"sql": "select 1"}\n```')["sql"] == "select 1"
    assert _parse_json_payload('Sure! {"sql": "select 2", "explanation": "x"}')["sql"] == "select 2"
    with pytest.raises(ValueError):
        _parse_json_payload("no json here")
