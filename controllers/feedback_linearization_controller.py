import numpy as np
from models.manipulator_model import ManiuplatorModel
from .controller import Controller


class FeedbackLinearizationController(Controller):
    def __init__(self, Tp, kp=None, kd=None, model=None):
        self.model = model if model is not None else ManiuplatorModel(Tp)
        self.Kp = np.diag([25., 25.]) if kp is None else np.asarray(kp)
        self.Kd = np.diag([10., 10.]) if kd is None else np.asarray(kd)

    def calculate_control(self, x, q_r, q_r_dot, q_r_ddot):
        """
        Please implement the feedback linearization using self.model (which you have to implement also),
        robot state x and desired control v.
        """
        q = x[:2]
        q_dot = x[2:]
        e = q_r - q
        e_dot = q_r_dot - q_dot
        v = q_r_ddot + self.Kd @ e_dot + self.Kp @ e
        u = self.model.M(x) @ v[:, np.newaxis] + self.model.C(x) @ q_dot[:, np.newaxis]
        return u
