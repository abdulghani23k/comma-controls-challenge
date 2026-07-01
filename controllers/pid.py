import numpy as np
from controllers import BaseController

DT = 0.1


class Controller(BaseController):

    def __init__(self):

        self.integral = 0.0
        self.prev_error = 0.0
        self.d_filtered = 0.0
        self.last_output = 0.0

    def gains(self, v):

        if v < 10:
            return 0.45, 0.10, 0.020

        elif v < 20:
            return 0.30, 0.07, 0.015

        elif v < 30:
            return 0.20, 0.04, 0.010

        return 0.12, 0.02, 0.005

    def update(
        self,
        target_lataccel,
        current_lataccel,
        state,
        future_plan=None
    ):

        v = max(state.v_ego, 0.1)

        kp, ki, kd = self.gains(v)

        lookahead = target_lataccel

        if (
            future_plan is not None
            and hasattr(future_plan, "lataccel")
            and len(future_plan.lataccel) > 0
        ):

            idx = min(
                max(int(v / 5), 1),
                len(future_plan.lataccel) - 1
            )

            lookahead = future_plan.lataccel[idx]

        error = (
            0.85 *
            (target_lataccel - current_lataccel)
            +
            0.15 *
            (lookahead - current_lataccel)
        )

        self.integral += error * DT

        self.integral = np.clip(
            self.integral,
            -3.0,
            3.0
        )

        raw_d = (
            error
            - self.prev_error
        ) / DT

        # derivative clipping
        raw_d = np.clip(
            raw_d,
            -5.0,
            5.0
        )

        # heavy filtering
        self.d_filtered = (
            0.95 *
            self.d_filtered
            +
            0.05 *
            raw_d
        )

        preview = 0.0

        if (
            future_plan is not None
            and hasattr(future_plan, "lataccel")
            and len(future_plan.lataccel) > 0
        ):

            preview = np.mean(
                future_plan.lataccel[
                    :min(
                        10,
                        len(future_plan.lataccel)
                    )
                ]
            )

        preview_gain = 0.06

        feedforward = (
            0.12 *
            target_lataccel
        )

        roll_comp = (
            0.15 *
            state.roll_lataccel
        )

        u = (

            feedforward

            + preview_gain * preview

            + roll_comp

            + kp * error

            + ki * self.integral

            + kd * self.d_filtered
        )

        if abs(error) > 1.5:
            MAX_RATE = 0.25

        elif abs(error) > 0.7:
            MAX_RATE = 0.18

        else:
            MAX_RATE = 0.12

        u = np.clip(
            u,
            self.last_output - MAX_RATE,
            self.last_output + MAX_RATE
        )

        u = np.clip(
            u,
            -2.0,
            2.0
        )

        if not np.isfinite(u):
            u = self.last_output

      

        self.prev_error = error
        self.last_output = u

        return float(u)