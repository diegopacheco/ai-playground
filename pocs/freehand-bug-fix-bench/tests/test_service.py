from bench.domain import Kind, RunStatus, Step
from tests.fakes import LRU_FIX, EditingHarness, RecordingReviewer, service


def run(harness, reviewer, tmp_path):
    bench, store = service(harness, reviewer, tmp_path)
    fixture = bench.fixtures()[2]
    from bench.runs import Run
    store.add(Run(id="run1", fixture_id=fixture.id))
    bench.execute("run1", fixture)
    return store.get("run1")


def test_real_fix_is_verified_by_the_original_tests_and_reviewed(tmp_path):
    reviewer = RecordingReviewer()
    result = run(EditingHarness(LRU_FIX), reviewer, tmp_path)
    assert result.status == RunStatus.FIXED
    bug, diff, passed = reviewer.seen[0]
    assert passed and "move_to_end(key)" in diff and "recently used" in bug


def test_diff_has_only_source_changes_not_bytecode_from_test_runs(tmp_path):
    reviewer = RecordingReviewer()
    run(EditingHarness(LRU_FIX), reviewer, tmp_path)
    diff = reviewer.seen[0][1]
    assert "cache.py" in diff and ".pyc" not in diff


def test_machine_paths_never_reach_the_ui(tmp_path):
    result = run(EditingHarness({}), RecordingReviewer(), tmp_path)
    leaked = [e for e in result.events if str(tmp_path.resolve()) in e.message or str(tmp_path) in e.message]
    assert leaked == []
    baseline = [e.message for e in result.events if e.step == Step.BASELINE and "Traceback" in e.message]
    assert baseline and all('File "<workspace>/' in m for m in baseline)


def test_os_user_name_is_masked_in_agent_output(tmp_path):
    import getpass
    from bench.domain import BenchEvent, HarnessResult, Kind
    class ListingHarness:
        def fix(self, task, cwd, emit):
            emit(BenchEvent(Step.HARNESS, Kind.OUTPUT, f"drwxr-xr-x 3 {getpass.getuser()} staff 96 {cwd}"))
            return HarnessResult(status="ok", summary="", model="fake", meter="")
    result = run(ListingHarness(), RecordingReviewer(), tmp_path)
    shown = [e.message for e in result.events if e.kind == Kind.OUTPUT and e.step == Step.HARNESS]
    assert shown == ["drwxr-xr-x 3 <user> staff 96 <workspace>"]


def test_agent_that_rewrites_the_tests_does_not_get_credit(tmp_path):
    cheat = {"tests/test_cache.py": ("self.assertIsNone(cache.get(\"b\"))", "pass")}
    result = run(EditingHarness(cheat), RecordingReviewer(), tmp_path)
    assert result.status == RunStatus.NOT_FIXED
    assert any("changed test files" in e.message for e in result.events if e.step == Step.VERIFY)


def test_agent_that_changes_nothing_is_not_fixed_and_reviewer_knows(tmp_path):
    reviewer = RecordingReviewer("VERDICT: REJECT")
    result = run(EditingHarness({}), reviewer, tmp_path)
    assert result.status == RunStatus.NOT_FIXED
    assert reviewer.seen[0][2] is False


def test_pipeline_runs_every_step_in_order_and_ends_with_finished(tmp_path):
    result = run(EditingHarness(LRU_FIX), RecordingReviewer(), tmp_path)
    starts = [e.step for e in result.events if e.kind == Kind.STEP_START]
    assert starts == [Step.WORKSPACE, Step.BASELINE, Step.HARNESS, Step.VERIFY, Step.DIFF, Step.REVIEW]
    assert result.events[-1].kind == Kind.FINISHED
