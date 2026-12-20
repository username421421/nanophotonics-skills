"""inspect_results.py lists names by default and fetches only what was asked for."""

from __future__ import annotations

import contextlib
import io
import unittest

import numpy

import _support  # noqa: F401  (puts scripts/ on sys.path)

import inspect_results


class FakeError(Exception):
    pass


class FakeSession:
    """A solved project with two monitors, the solver object and one sweep.

    Every call that would transfer a dataset - getresult(name, result) and
    getsweepresult(sweep, result) - is recorded in `fetched`.
    """

    def __init__(self, have_results=True, unfetchable=()):
        self.objects = {
            "FDTD": {"type": "FDTD", "results": ["x", "y", "z", "status"], "have": have_results},
            "T_out": {"type": "DFTMonitor", "results": ["T", "E"], "have": have_results},
            "R_in": {"type": "DFTMonitor", "results": ["T"], "have": have_results},
        }
        self.sweeps = {"width_sweep": ["T_vs_width"]}
        self.scope = "::model"
        self.fetched = []
        self.sweep_calls = []
        # (owner, result) pairs that are listed by name but raise on transfer -
        # what a dataset member such as a port's "neff" does.
        self.unfetchable = set(unfetchable)

    # ---- project state ----
    def version(self):
        return "8.35.4413"

    def layoutmode(self):
        return 0.0

    def haveresult(self, name=None):
        if name is None:
            return 1.0 if any(o["have"] for o in self.objects.values()) or self.sweeps else 0.0
        if name not in self.objects:
            raise FakeError("object not found")
        return 1.0 if self.objects[name]["have"] else 0.0

    def havesweepresult(self):
        return 1.0 if self.sweeps else 0.0

    # ---- names ----
    def getnamednumber(self, name):
        return 1.0 if name in self.objects else 0.0

    def getnamed(self, name, prop):
        if name not in self.objects:
            raise FakeError("in getnamed, no items matching the name %s were found" % name)
        return self.objects[name][prop]

    def getresult(self, name, result=None):
        if name not in self.objects:
            raise FakeError("object %s not found" % name)
        if result is None:
            return "\n".join(self.objects[name]["results"])
        self.fetched.append((name, result))
        if result not in self.objects[name]["results"]:
            raise FakeError("result not found")
        if (name, result) in self.unfetchable:
            raise FakeError("in getresult, the result %s is not available" % result)
        return {"Lumerical_dataset": {"geometry": "rectilinear", "parameters": [["lambda", "f"]],
                                      "attributes": [result]},
                "f": numpy.zeros(5), result: numpy.zeros((5, 1))}

    def getsweepresult(self, *args):
        self.sweep_calls.append(args)
        if not args:
            return "\n".join(self.sweeps)
        if len(args) == 1:
            return "\n".join(self.sweeps[args[0]])
        self.fetched.append(("sweep:" + args[0], args[1]))
        if ("sweep:" + args[0], args[1]) in self.unfetchable:
            raise FakeError("in getsweepresult, the result %s is not available" % args[1])
        return {"width": numpy.zeros(3), args[1]: numpy.zeros((3, 5))}

    # ---- tree walk ----
    def groupscope(self, scope=None):
        if scope is None:
            return self.scope
        if scope != "::model":
            raise FakeError("not a group")
        self.scope = scope

    def selectall(self):
        pass

    def getid(self):
        return "\n".join("::model::" + name for name in self.objects)

    def getdata(self, *args):
        return ""


def gather(session, *cli):
    args = inspect_results.build_parser().parse_args(["project.fsp", *cli])
    with contextlib.redirect_stderr(io.StringIO()):  # the version banner
        report = inspect_results.gather(session, args, numpy, [])
    report["project"] = "project.fsp"
    return report


class NamesOnlyByDefaultTests(unittest.TestCase):
    def test_default_lists_names_and_fetches_nothing(self):
        session = FakeSession()
        report = gather(session)
        self.assertEqual(session.fetched, [])
        self.assertTrue(report["objects_only"])
        self.assertEqual({o["name"]: o["results"] for o in report["objects"]},
                         {"FDTD": ["x", "y", "z", "status"], "T_out": ["T", "E"], "R_in": ["T"]})
        self.assertEqual([s["name"] for s in report["sweeps"]], ["width_sweep"])
        self.assertNotIn("data", report["sweeps"][0])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)

    def test_monitor_alone_lists_that_object_and_skips_sweeps(self):
        session = FakeSession()
        report = gather(session, "--monitor", "T_out")
        self.assertEqual(session.fetched, [])
        self.assertEqual(session.sweep_calls, [])
        self.assertEqual([o["name"] for o in report["objects"]], ["T_out"])
        self.assertFalse(report["sweeps_listed"])

    def test_text_report_says_nothing_was_transferred(self):
        buffer = io.StringIO()
        inspect_results.render_text(gather(FakeSession()), buffer)
        self.assertIn("no dataset was transferred", buffer.getvalue())


class ExplicitFetchTests(unittest.TestCase):
    def test_result_selector_fetches_exactly_one_dataset(self):
        session = FakeSession()
        report = gather(session, "--monitor", "T_out", "--result", "T")
        self.assertEqual(session.fetched, [("T_out", "T")])
        described = report["objects"][0]["data"]["T"]
        self.assertEqual(described["keys"]["T"]["shape"], [5, 1])

    def test_fetch_is_limited_to_the_named_monitor(self):
        session = FakeSession()
        gather(session, "--monitor", "T_out", "--fetch")
        self.assertEqual(sorted(session.fetched), [("T_out", "E"), ("T_out", "T")])

    def test_sweeps_are_fetched_only_with_include_sweeps(self):
        session = FakeSession()
        gather(session, "--fetch", "--monitor", "R_in")
        self.assertFalse(any(name.startswith("sweep:") for name, _ in session.fetched))
        session = FakeSession()
        report = gather(session, "--include-sweeps")
        self.assertEqual(session.fetched, [("sweep:width_sweep", "T_vs_width")])
        self.assertIn("T_vs_width", report["sweeps"][0]["data"])


class AbsentTargetTests(unittest.TestCase):
    def test_absent_monitor_is_a_distinct_failure_and_fetches_nothing(self):
        session = FakeSession()
        report = gather(session, "--monitor", "T_uot", "--fetch", "--include-sweeps")
        self.assertEqual(report["missing"]["monitors"], ["T_uot"])
        self.assertEqual(session.fetched, [])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NOT_FOUND)
        self.assertIn("T_out", report["missing"]["suggestions"]["T_uot"])
        buffer = io.StringIO()
        inspect_results.render_text(report, buffer)
        self.assertIn("NOT FOUND", buffer.getvalue())

    def test_one_absent_monitor_blocks_fetching_the_valid_one(self):
        session = FakeSession()
        report = gather(session, "--monitor", "T_out", "--monitor", "missing", "--fetch")
        self.assertEqual(session.fetched, [])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NOT_FOUND)

    def test_absent_result_is_a_distinct_failure_and_fetches_nothing(self):
        session = FakeSession()
        report = gather(session, "--monitor", "R_in", "--result", "E")
        self.assertEqual(report["missing"]["results"], [("R_in", "E")])
        self.assertEqual(session.fetched, [])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NOT_FOUND)

    def test_result_absent_everywhere_fails_without_monitor(self):
        session = FakeSession()
        report = gather(session, "--result", "nope")
        self.assertEqual(report["missing"]["results"], [(None, "nope")])
        self.assertEqual(session.fetched, [])

    def test_unrelated_sweep_does_not_make_an_empty_monitor_a_success(self):
        session = FakeSession(have_results=False)
        report = gather(session, "--monitor", "T_out")
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NO_RESULTS)

    def test_listed_sweep_does_not_make_an_empty_monitor_a_success_either(self):
        # --include-sweeps puts a populated sweep in the report; the question was
        # still about T_out, which holds nothing.
        session = FakeSession(have_results=False)
        report = gather(session, "--monitor", "T_out", "--include-sweeps")
        self.assertTrue(report["sweeps"][0]["results"])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NO_RESULTS)

    def test_sweep_result_does_not_satisfy_a_request_made_of_a_monitor(self):
        # T_out has no result called T_vs_width. A sweep that does must not turn
        # the request into a success that fetched something else.
        session = FakeSession()
        report = gather(session, "--monitor", "T_out", "--result", "T_vs_width",
                        "--include-sweeps")
        self.assertEqual(report["missing"]["results"], [("T_out", "T_vs_width")])
        self.assertEqual(session.fetched, [])
        self.assertNotIn("data", report["sweeps"][0])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NOT_FOUND)

    def test_sweep_result_is_reachable_without_a_monitor(self):
        session = FakeSession()
        report = gather(session, "--result", "T_vs_width", "--include-sweeps")
        self.assertEqual(report["missing"]["results"], [])
        self.assertEqual(session.fetched, [("sweep:width_sweep", "T_vs_width")])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)

    def test_sweep_result_without_include_sweeps_is_not_found(self):
        session = FakeSession()
        report = gather(session, "--result", "T_vs_width")
        self.assertEqual(report["missing"]["results"], [(None, "T_vs_width")])
        self.assertEqual(session.fetched, [])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_NOT_FOUND)


class SelectionBeforeTruncationTests(unittest.TestCase):
    """The display cap must never decide what can be selected."""

    def crowded_session(self):
        session = FakeSession()
        names = ["r%02d" % index for index in range(inspect_results.MAX_RESULTS + 5)]
        session.objects["T_out"]["results"] = names
        return session, names

    def test_result_beyond_the_display_cap_is_fetched(self):
        session, names = self.crowded_session()
        beyond = names[-1]
        report = gather(session, "--monitor", "T_out", "--result", beyond)
        self.assertEqual(session.fetched, [("T_out", beyond)])
        entry = report["objects"][0]
        self.assertIn(beyond, entry["data"])
        self.assertIn(beyond, entry["results"])
        self.assertEqual(entry["total_results"], len(names))
        self.assertTrue(entry["truncated_results"])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)

    def test_result_beyond_the_cap_is_found_without_a_monitor(self):
        session, names = self.crowded_session()
        report = gather(session, "--result", names[-1])
        self.assertEqual(report["missing"]["results"], [])
        self.assertEqual(session.fetched, [("T_out", names[-1])])

    def test_names_only_listing_reports_how_many_are_hidden(self):
        session, names = self.crowded_session()
        report = gather(session, "--monitor", "T_out")
        entry = report["objects"][0]
        self.assertEqual(len(entry["results"]), inspect_results.MAX_RESULTS)
        buffer = io.StringIO()
        inspect_results.render_text(report, buffer)
        self.assertIn("%d of %d shown" % (inspect_results.MAX_RESULTS, len(names)),
                      buffer.getvalue())

    def test_sweep_result_beyond_the_cap_is_fetched(self):
        session = FakeSession()
        names = ["s%02d" % index for index in range(inspect_results.MAX_RESULTS + 3)]
        session.sweeps["width_sweep"] = names
        report = gather(session, "--result", names[-1], "--include-sweeps")
        self.assertEqual(session.fetched, [("sweep:width_sweep", names[-1])])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)

    def test_sweep_beyond_the_sweep_cap_is_reachable_by_result_name(self):
        session = FakeSession()
        session.sweeps = {"sweep%02d" % index: ["common"]
                          for index in range(inspect_results.MAX_SWEEPS + 2)}
        last = "sweep%02d" % (inspect_results.MAX_SWEEPS + 1)
        session.sweeps[last] = ["only_here"]
        report = gather(session, "--result", "only_here", "--include-sweeps")
        self.assertEqual(session.fetched, [("sweep:" + last, "only_here")])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)


class FailedTransferTests(unittest.TestCase):
    """A requested dataset that does not come across is a failure, not exit 0."""

    def test_requested_result_that_cannot_be_transferred_fails(self):
        session = FakeSession(unfetchable={("T_out", "E")})
        report = gather(session, "--monitor", "T_out", "--result", "E")
        self.assertEqual(session.fetched, [("T_out", "E")])
        self.assertEqual(report["failed"]["transfers"], [("T_out", "E")])
        self.assertTrue(report["failed"]["request_unmet"])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_FETCH_FAILED)
        buffer = io.StringIO()
        inspect_results.render_text(report, buffer)
        self.assertIn("FAILED TRANSFERS", buffer.getvalue())

    def test_one_failed_requested_result_fails_even_if_another_came_across(self):
        session = FakeSession(unfetchable={("T_out", "E")})
        report = gather(session, "--monitor", "T_out", "--result", "T", "--result", "E")
        self.assertIn("keys", report["objects"][0]["data"]["T"])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_FETCH_FAILED)

    def test_requested_sweep_result_that_cannot_be_transferred_fails(self):
        session = FakeSession(unfetchable={("sweep:width_sweep", "T_vs_width")})
        report = gather(session, "--result", "T_vs_width", "--include-sweeps")
        self.assertEqual(report["failed"]["transfers"], [("sweep width_sweep", "T_vs_width")])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_FETCH_FAILED)

    def test_partial_failure_under_fetch_is_reported_but_not_fatal(self):
        # --fetch asks for everything listed; some listed names are dataset
        # members that cannot be fetched on their own.
        session = FakeSession(unfetchable={("T_out", "E")})
        report = gather(session, "--monitor", "T_out", "--fetch")
        self.assertEqual(report["failed"]["transfers"], [("T_out", "E")])
        self.assertFalse(report["failed"]["request_unmet"])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)
        buffer = io.StringIO()
        inspect_results.render_text(report, buffer)
        self.assertIn("FAILED TRANSFERS", buffer.getvalue())

    def test_fetch_that_transfers_nothing_fails(self):
        session = FakeSession(unfetchable={("R_in", "T")})
        report = gather(session, "--monitor", "R_in", "--fetch")
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_FETCH_FAILED)

    def test_successful_fetch_reports_no_failure(self):
        report = gather(FakeSession(), "--monitor", "T_out", "--result", "T")
        self.assertEqual(report["failed"]["transfers"], [])
        self.assertFalse(report["failed"]["request_unmet"])
        self.assertEqual(inspect_results.exit_code(report), inspect_results.EXIT_OK)


if __name__ == "__main__":
    unittest.main()
