import pytest

from src.finqa_executor import execute_program, program_operands, split_program, str_to_num


@pytest.mark.parametrize(
    "prog,val",
    [
        ("subtract(5829, 5735)", 94.0),
        ("subtract(153.7, 139.9), divide(#0, 139.9)", round((153.7 - 139.9) / 139.9, 5)),
        ("add(1, 2), add(#0, const_100)", 103.0),
        ("multiply(const_m1, 5)", -5.0),
        ("divide(12%, const_2)", 0.06),
        ("exp(2, 3)", 8.0),
    ],
)
def test_binary_programs(prog, val):
    r = execute_program(prog)
    assert r.ok and r.value == pytest.approx(val)


def test_greater_returns_yes_no():
    assert execute_program("greater(5, 3)").value == "yes"
    assert execute_program("greater(3, 5)").value == "no"


def test_table_ops_use_last_matching_row():
    table = [["", "a", "b"], ["q", "$ 1", "3"], ["x", "10", "20"], ["q", "5", "7 ( 7 )"]]
    assert execute_program("table_sum(q, none)", table).value == 12.0
    assert execute_program("table_max(x, none)", table).value == 20.0
    assert execute_program("table_average(q, none)", table).value == 6.0


@pytest.mark.parametrize(
    "prog",
    ["", "none", "foo(1, 2)", "add(1)", "add(1, 2, 3)", "divide(1, 0)", "add(#3, 1)", "table_sum(q, none)", "add(1, abc)"],
)
def test_failures_never_raise(prog):
    r = execute_program(prog)
    assert not r.ok and r.as_answer() is None


def test_boolean_step_cannot_feed_arithmetic():
    assert not execute_program("greater(5, 3), add(#0, 1)").ok


def test_helpers():
    assert str_to_num("const_m1") == -1.0 and str_to_num("5,735") == 5735.0
    assert split_program("add(1, 2), EOF") == [("add", ["1", "2"])]
    assert program_operands("subtract(5829, #0), divide(const_100, 2%)") == ["5829", "2%"]


def test_executor_reproduces_every_gold_program(train_split, test_split):
    """P1-1 acceptance: >= 99.5% agreement with exe_ans; measured 100% on the pinned commit."""
    from src.finqa_data import load_split

    recs = train_split + load_split("dev") + test_split
    bad = []
    for ex in recs:
        r = execute_program(ex["qa"]["program"], ex["table"])
        gt = ex["qa"]["exe_ans"]
        ok = r.ok and (
            r.value == gt
            if isinstance(gt, str)
            else (not isinstance(r.value, str) and abs(r.value - gt) <= max(1e-4, abs(gt) * 1e-3))
        )
        if not ok:
            bad.append(ex["id"])
    assert len(bad) / len(recs) <= 0.005, bad[:10]
    assert bad == []
