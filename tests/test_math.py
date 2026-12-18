import math
import unittest

import numpy as np

from robotutor.math.angles import wrap_angle
from robotutor.math.covariance import (
    check_covariance,
    covariance_from_correlations,
    predict_covariance,
    state_covariance_augmentation,
)
from robotutor.math.kalman import ekf_update, innovation, kalman_gain, kalman_predict
from robotutor.math.mdp import bounded_transition_row, extract_greedy_policy, value_iteration
from robotutor.math.particles import (
    effective_sample_size,
    normalize_particle_weights,
    particle_propagation,
    systematic_resampling,
)
from robotutor.math.probability import bayes_update, gaussian_logpdf, multivariate_gaussian_logpdf, occupancy_log_odds_update
from robotutor.math.registry import execute
from robotutor.math.slam import (
    bearing_jacobian,
    bearing_measurement,
    bearing_only_ekf_update,
    finite_difference_jacobian,
    range_bearing_jacobian,
    range_jacobian,
    range_measurement,
)
from robotutor.math.symbolic import ExpressionError, differentiate, motion_model


class ProbabilityTests(unittest.TestCase):
    def test_bayes_normalization(self):
        result = bayes_update([0.2, 0.8], [0.5, 0.25])
        self.assertAlmostEqual(result["normalization_constant"], 0.3)
        self.assertAlmostEqual(result["posterior"][0], 1 / 3)
        self.assertAlmostEqual(result["posterior"][1], 2 / 3)

    def test_bayes_rejects_zero_mass(self):
        with self.assertRaises(ValueError):
            bayes_update([0.0, 0.0], [1.0, 1.0])

    def test_gaussian_logpdf_matches_density(self):
        result = gaussian_logpdf(0.0, 0.0, 1.0)
        self.assertAlmostEqual(result["logpdf"], -0.5 * math.log(2 * math.pi))

    def test_multivariate_rejects_asymmetric_covariance(self):
        with self.assertRaises(ValueError):
            multivariate_gaussian_logpdf([0, 0], [0, 0], [[1, 0.2], [0.0, 1]])

    def test_log_weight_normalization_is_stable(self):
        result = normalize_particle_weights(log_weights=[-1000, -1000, -1001])
        self.assertAlmostEqual(sum(result["normalized_weights"]), 1.0)
        self.assertGreater(result["normalized_weights"][0], result["normalized_weights"][2])

    def test_occupancy_log_odds(self):
        result = occupancy_log_odds_update(0.0, 0.8, 0.0)
        self.assertAlmostEqual(result["updated_log_odds"], 0.8)


class CovarianceTests(unittest.TestCase):
    def test_correlation_construction(self):
        result = covariance_from_correlations([2, 3], [[1, 0.5], [0.5, 1]])
        self.assertEqual(result["covariance"], [[4.0, 3.0], [3.0, 9.0]])
        self.assertTrue(result["positive_semidefinite"])
        entry = result["contributions"][1]
        self.assertEqual(entry["formula"], "rho_ij * sigma_i * sigma_j")
        self.assertAlmostEqual(entry["covariance"], 3.0)

    def test_invalid_covariance_is_not_repaired(self):
        original = [[1.0, 0.0], [0.0, -1.0]]
        result = check_covariance(original)
        self.assertFalse(result["positive_semidefinite"])
        self.assertEqual(result["covariance"][1][1], -1.0)
        self.assertIn("1e-09", f"{result['eigenvalue_tolerance']:.0e}")

    def test_control_noise_is_distinct_from_state_noise(self):
        state = predict_covariance([[1]], [[1]], [[0.25]], process_noise_is_state_space=True)
        control = predict_covariance([[1]], [[1]], [[0.25]], B=[[2]], process_noise_is_state_space=False)
        self.assertEqual(state["predicted_covariance"], [[1.25]])
        self.assertEqual(control["predicted_covariance"], [[2.0]])
        self.assertEqual(control["convention"], "control_space_Q")

    def test_augmentation_shape(self):
        result = state_covariance_augmentation([[1, 0.2], [0.2, 1]], [[3]])
        self.assertEqual(result["state_dimension"], 3)
        self.assertEqual(result["covariance"][2][2], 3)
        self.assertEqual(result["covariance"][0][2], 0)


class KalmanTests(unittest.TestCase):
    def test_scalar_joseph_update(self):
        result = ekf_update([0], [[1]], [[1]], [[1]], [1])
        self.assertAlmostEqual(result["kalman_gain"][0][0], 0.5)
        self.assertAlmostEqual(result["posterior_state"][0], 0.5)
        self.assertAlmostEqual(result["posterior_covariance"][0][0], 0.5)
        self.assertEqual(result["shapes"]["kalman_gain"], [1, 1])

    def test_cross_covariance_updates_unobserved_state(self):
        result = kalman_gain([[1, 0.5], [0.5, 2]], [[1, 0]], [[1]])
        self.assertAlmostEqual(result["kalman_gain"][0][0], 0.5)
        self.assertAlmostEqual(result["kalman_gain"][1][0], 0.25)

    def test_dimension_error_names_the_matrix(self):
        with self.assertRaises(ValueError) as caught:
            kalman_predict([0, 0], [[1, 0], [0, 1]], [[1]], [[1]])
        self.assertIn("F", str(caught.exception))

    def test_angle_wrap_interval(self):
        self.assertAlmostEqual(wrap_angle(math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(-3 * math.pi / 2), math.pi / 2)
        residual = innovation([-3.1], [3.1], angular_indices=[0])["innovation"][0]
        expected = (-6.2 + math.pi) % (2 * math.pi) - math.pi
        self.assertAlmostEqual(residual, expected)
        plain = innovation([-3.1], [3.1])["innovation"][0]
        self.assertAlmostEqual(plain, -6.2)


class SlamTests(unittest.TestCase):
    def test_fixed_heading_bearing_jacobian(self):
        result = bearing_jacobian([0, 0, 1, 0], 0, "xy_fixed_heading", heading=0)
        self.assertEqual(result["full_jacobian_shape"], [1, 4])
        np.testing.assert_allclose(result["full_jacobian"], [[0, -1, 0, 1]])
        self.assertAlmostEqual(bearing_measurement([0, 0, 1, 0], 0, "xy_fixed_heading", heading=0)["predicted_observation"][0], 0)

    def test_other_landmark_columns_are_zero(self):
        result = bearing_jacobian([0, 0, 1, 0, 0, 1], 1, "xy_fixed_heading", heading=0)
        row = result["full_jacobian"][0]
        self.assertAlmostEqual(row[2], 0)
        self.assertAlmostEqual(row[3], 0)
        self.assertAlmostEqual(row[4], -1)
        self.assertIn("cross-covariance", result["note"])

    def test_analytic_jacobians_match_finite_differences(self):
        state = np.array([0.2, -0.4, 0.3, 1.5, 0.7])

        def bearing(point):
            return bearing_measurement(point, 0, "xytheta")["predicted_observation"]

        def distance(point):
            return range_measurement(point, 0, "xytheta")["predicted_observation"]

        np.testing.assert_allclose(
            bearing_jacobian(state, 0, "xytheta")["full_jacobian"],
            finite_difference_jacobian(bearing, state),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            range_jacobian(state, 0, "xytheta")["full_jacobian"],
            finite_difference_jacobian(distance, state),
            atol=1e-6,
        )
        stacked = range_bearing_jacobian(state, 0, "xytheta")["full_jacobian"]
        self.assertEqual(len(stacked), 2)
        self.assertEqual(len(stacked[0]), 5)

    def test_same_position_is_rejected(self):
        with self.assertRaises(ValueError):
            bearing_jacobian([1, 1, 1, 1], 0, "xy_fixed_heading", heading=0)

    def test_landmark_index_is_zero_based(self):
        with self.assertRaises(ValueError) as caught:
            bearing_jacobian([0, 0, 1, 0], 1, "xy_fixed_heading", heading=0)
        self.assertIn("zero-based", str(caught.exception))


class SymbolicTests(unittest.TestCase):
    def test_scalar_angle_jacobian(self):
        result = motion_model("scalar_angle_integration")
        numeric = differentiate(
            [
                {
                    "op": "add",
                    "args": [
                        {"symbol": "theta"},
                        {"op": "mul", "args": [{"symbol": "omega"}, {"symbol": "dt"}]},
                    ],
                }
            ],
            ["theta", "omega", "dt"],
            ["theta", "omega", "dt"],
            {"theta": 0, "omega": 0.1, "dt": 0.2},
        )
        np.testing.assert_allclose(numeric["numeric_jacobian"], [[1, 0.2, 0.1]])
        self.assertIn("external input", result["assumption"])

    def test_string_expressions_are_rejected(self):
        with self.assertRaises(ExpressionError):
            differentiate("sin(theta)", ["theta"], ["theta"])

    def test_code_operations_are_rejected(self):
        with self.assertRaises(ExpressionError):
            differentiate({"op": "eval", "args": [{"symbol": "theta"}]}, ["theta"], ["theta"])

    def test_bearing_template_matches_slam_jacobian(self):
        values = {"x": 0.2, "y": -0.4, "theta": 0.3, "lx": 1.5, "ly": 0.7}
        symbolic = differentiate(
            motion_expression_bearing(),
            ["x", "y", "theta", "lx", "ly"],
            ["x", "y", "theta", "lx", "ly"],
            values,
        )
        analytic = bearing_jacobian([0.2, -0.4, 0.3, 1.5, 0.7], 0, "xytheta")["full_jacobian"]
        np.testing.assert_allclose(symbolic["numeric_jacobian"], analytic, atol=1e-8)


def motion_expression_bearing():
    return motion_model("bearing")["expressions"] and [
        {
            "op": "sub",
            "args": [
                {
                    "op": "atan2",
                    "args": [
                        {"op": "sub", "args": [{"symbol": "ly"}, {"symbol": "y"}]},
                        {"op": "sub", "args": [{"symbol": "lx"}, {"symbol": "x"}]},
                    ],
                },
                {"symbol": "theta"},
            ],
        }
    ]


class ParticleAndMdpTests(unittest.TestCase):
    def test_process_noise_is_applied_once(self):
        result = particle_propagation(
            [[0, 0], [1, 1]],
            model="xy_velocity",
            control=[1, 0, 2],
            process_noise_std=[0, 0],
            seed=1,
        )
        self.assertEqual(result["particles"], [[2.0, 0.0], [3.0, 1.0]])

    def test_effective_sample_size_and_reproducible_resample(self):
        weights = [0.2, 0.2, 0.6]
        ess = effective_sample_size(weights)
        self.assertAlmostEqual(ess["effective_sample_size"], 1 / 0.44)
        first = systematic_resampling(weights, seed=7)
        second = systematic_resampling(weights, seed=7)
        self.assertEqual(first["indices"], second["indices"])
        self.assertTrue(all(abs(value - 1 / 3) < 1e-12 for value in first["resampled_weights"]))
        with self.assertRaises(ValueError):
            effective_sample_size([0.2, 0.2])

    def test_value_iteration_closed_form(self):
        result = value_iteration(
            [[[0.5, 0.5]], [[0.0, 1.0]]],
            [[2.0], [0.0]],
            0.5,
            terminals=[1],
        )
        self.assertAlmostEqual(result["values"][0], 8 / 3, places=5)
        self.assertAlmostEqual(result["values"][1], 0.0, places=5)
        self.assertTrue(result["converged"])

    def test_boundary_probability_accumulates(self):
        result = bounded_transition_row(0, 0, 1, 1, [(0.5, 1, 0), (0.5, -1, 0)])
        self.assertEqual(len(result["cells"]), 1)
        self.assertAlmostEqual(result["cells"][0]["probability"], 1.0)

    def test_greedy_tie_uses_lowest_index(self):
        self.assertEqual(extract_greedy_policy([[1.0, 3.0, 3.0]])["policy"], [1])

    def test_discount_convention_is_explicit(self):
        standard = value_iteration([[[1.0]]], [[2.0]], 0.5, reward_convention="standard")
        other = value_iteration([[[1.0]]], [[2.0]], 0.5, reward_convention="discount_reward_and_successor")
        self.assertAlmostEqual(standard["values"][0], 4.0, places=4)
        self.assertAlmostEqual(other["values"][0], 2.0, places=4)


class BearingOnlyEkfUpdateTests(unittest.TestCase):
    def test_matches_composed_tools_for_several_geometries(self):
        cases = [
            {
                "robot_position": [2, 1],
                "landmark_positions": [[-1, 3], [4, 2]],
                "landmark_number": 2,
                "heading": 0.0,
                "covariance_scale": 0.1,
                "measured_bearing": 0.513647609,
                "measurement_variance": 0.01,
            },
            {
                "robot_position": [0.0, 0.0],
                "landmark_positions": [[3.0, -1.0]],
                "landmark_index": 0,
                "heading": 0.4,
                "P_pred": [[0.2, 0.01, 0.0, 0.0], [0.01, 0.2, 0.0, 0.0], [0.0, 0.0, 0.5, 0.02], [0.0, 0.0, 0.02, 0.5]],
                "measured_bearing": -1.2,
                "measurement_variance": 0.04,
            },
            {
                "state": [1.0, -2.0, 0.3, 4.0, 1.0, -2.0, 5.0, 8.0, 0.5],
                "layout": "xytheta",
                "landmark_index": 2,
                "P_pred": np.eye(9).tolist(),
                "measured_bearing": 1.1,
                "R": [[0.03]],
            },
        ]
        for case in cases:
            with self.subTest(case=case.get("landmark_number", case.get("landmark_index"))):
                result = bearing_only_ekf_update(layout=case.get("layout", "xy_fixed_heading"), **{k: v for k, v in case.items() if k != "layout"})
                state = result["state"]
                index = result["landmark_index_zero_based"]
                layout = result["layout"]
                heading = result["heading_radians"]
                jacobian = bearing_jacobian(state, index, layout, heading=heading)
                self.assertEqual(result["measurement_jacobian"], jacobian["full_jacobian"])
                self.assertAlmostEqual(result["predicted_bearing"], jacobian["predicted_observation"][0])
                self.assertEqual(result["steps"][0], "validate_state_layout_and_landmark")
                self.assertEqual(result["covariance_update"], "Joseph form (I-KH) P (I-KH)^T + K R K^T")
                self.assertEqual(len(result["posterior_state"]), len(state))
                self.assertEqual(len(result["posterior_covariance"]), len(state))
                self.assertEqual(len(result["kalman_gain"]), len(state))

    def test_zero_jacobian_column_can_have_nonzero_gain(self):
        covariance = np.eye(6) * 0.2
        covariance[4, 1] = covariance[1, 4] = 0.05
        result = bearing_only_ekf_update(
            layout="xy_fixed_heading",
            robot_position=[0.0, 0.0],
            landmark_positions=[[1.0, 0.0], [0.0, 2.0]],
            landmark_index=0,
            heading=0.0,
            P_pred=covariance.tolist(),
            measured_bearing=0.2,
            measurement_variance=0.05,
        )
        jacobian = result["measurement_jacobian"][0]
        self.assertEqual(jacobian[4], 0.0)
        self.assertEqual(jacobian[5], 0.0)
        self.assertNotAlmostEqual(result["kalman_gain"][4][0], 0.0)

    def test_bearing_innovation_wraps(self):
        result = bearing_only_ekf_update(
            layout="xy_fixed_heading",
            robot_position=[0.0, 0.0],
            landmark_positions=[[-1.0, 0.1]],
            landmark_index=0,
            heading=0.0,
            covariance_scale=0.1,
            measured_bearing=3.0,
            measurement_variance=0.02,
        )
        self.assertLess(result["innovation"][0], 0.0)
        self.assertGreater(result["innovation"][0], -math.pi)

    def test_rejects_inconsistent_landmark_labels_and_singular_geometry(self):
        with self.assertRaises(Exception):
            bearing_only_ekf_update(
                layout="xy_fixed_heading",
                robot_position=[0, 0],
                landmark_positions=[[1, 1]],
                landmark_index=0,
                landmark_number=2,
                heading=0.0,
                covariance_scale=0.1,
                measured_bearing=0.1,
                measurement_variance=0.01,
            )
        with self.assertRaises(Exception):
            bearing_only_ekf_update(
                layout="xy_fixed_heading",
                state=[1, 1, 1, 1],
                landmark_index=0,
                heading=0.0,
                covariance_scale=0.1,
                measured_bearing=0.1,
                measurement_variance=0.01,
            )

    def test_registry_returns_every_intermediate(self):
        run = execute(
            "bearing_only_ekf_update",
            {
                "layout": "xy_fixed_heading",
                "robot_position": [2, 1],
                "landmark_positions": [[-1, 3], [4, 2]],
                "landmark_number": 2,
                "heading": 0.0,
                "covariance_scale": 0.1,
                "measured_bearing": 0.513647609,
                "measurement_variance": 0.01,
            },
        )
        self.assertTrue(run.ok, run.error)
        for key in (
            "predicted_bearing",
            "measurement_jacobian",
            "innovation",
            "innovation_covariance",
            "kalman_gain",
            "posterior_state",
            "posterior_covariance",
        ):
            self.assertIn(key, run.output)
        self.assertEqual(run.output["measurement_jacobian_shape"], [1, 6])
        self.assertAlmostEqual(run.output["innovation"][0], 0.05, places=5)


class RegistryTests(unittest.TestCase):
    def test_unknown_tool_is_not_executed(self):
        run = execute("os.system", {"command": "echo nope"})
        self.assertFalse(run.ok)
        self.assertIn("not registered", run.error)

    def test_bad_arguments_do_not_run(self):
        run = execute("kalman_gain", {"P_pred": [[1]], "H": [[1, 0]], "R": [[1]]})
        self.assertFalse(run.ok)
        self.assertIn("H", run.error)

    def test_builtin_python_tool_is_absent(self):
        from robotutor.math.registry import REGISTRY

        self.assertNotIn("python", REGISTRY)
        run = execute("wrap_angle", {"angle": math.pi})
        self.assertTrue(run.ok)
        self.assertAlmostEqual(run.output["wrapped"], -math.pi)


if __name__ == "__main__":
    unittest.main()
