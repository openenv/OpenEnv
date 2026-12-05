import unittest

from pydantic import ValidationError

from warehouse import SUBJECT, WAREHOUSE, Warehouse, WarehouseAction, WarehouseState, mismatches


class WarehouseAcceptance(unittest.TestCase):
    def setUp(self):
        self.env = Warehouse()

    def verify(self, state):
        return mismatches(state, subject=SUBJECT, warehouse=WAREHOUSE, revision=5)

    def test_delayed_preview_does_not_identify_reason(self):
        statuses = []
        diagnostics = []
        for variant in ("intended", "wrong"):
            statuses.append(self.env.reset(seed=1, variant=variant).status)
            diagnostics.append(self.verify(self.env.state))
        self.assertEqual(statuses, ["DELAYED", "DELAYED"])
        self.assertEqual(diagnostics, [(), ("inventory.available", "reservation.status")])

    def test_missing_and_stale_record(self):
        expected = {"missing": ("reservation.present",), "stale": ("reservation.revision",)}
        for variant, fields in expected.items():
            with self.subTest(variant=variant):
                r = self.env.reset(seed=1, variant=variant)
                self.assertEqual(r.status, "DELAYED")
                self.assertEqual(self.verify(self.env.state), fields)

    def test_repeated_reset_clears_mutation(self):
        self.env.reset(seed=1, episode_id="repeat")
        initial = self.env.state
        self.assertEqual(self.env.step(WarehouseAction(kind="replenish")).status, "READY")
        self.assertEqual(self.env.state.step_count, 1)
        self.env.reset(seed=1, episode_id="repeat")
        self.assertEqual(self.env.state, initial)
        self.assertEqual(self.verify(self.env.state), ())

    def test_state_typed_json_and_isolated_instances(self):
        self.env.reset(seed=1, episode_id="first")
        another = Warehouse()
        another.reset(seed=1, episode_id="second")
        self.env.step(WarehouseAction(kind="replenish"))
        state = another.state
        self.assertEqual(state, WarehouseState.model_validate_json(state.model_dump_json()))
        state.step_count = 100  # public snapshot is not a writable reference
        self.assertEqual(another.state.step_count, 0)
        self.assertEqual(another.state.episode_id, "second")
        self.assertEqual(self.verify(another.state), ())

    def test_invalid_reset_params_do_not_mutate_state(self):
        self.env.reset(seed=1, episode_id="first")
        original = self.env.state
        with self.assertRaises(ValidationError):
            self.env.reset(seed=-1, variant="stale")
        with self.assertRaises(ValidationError):
            self.env.reset(variant="not-a-variant")
        self.assertEqual(self.env.state, original)


if __name__ == "__main__":
    unittest.main()
