import numpy as np
from .controller import Controller
from models.manipulator_model import ManiuplatorModel


class MMAController(Controller):
    def __init__(self, Tp, kp=None, kd=None):
        # TODO: Fill the list self.models with 3 models of 2DOF manipulators with different m3 and r3
        # I:   m3=0.1,  r3=0.05
        # II:  m3=0.01, r3=0.01
        # III: m3=1.0,  r3=0.3
        self.Tp = Tp
        self.models = [
            ManiuplatorModel(Tp, m3=0.1, r3=0.05),
            ManiuplatorModel(Tp, m3=0.01, r3=0.01),
            ManiuplatorModel(Tp, m3=1.0, r3=0.3),
        ]
        self.i = 0
        self.Kp = np.diag([25., 25.]) if kp is None else np.asarray(kp)
        self.Kd = np.diag([10., 10.]) if kd is None else np.asarray(kd)
        self.prev_x = None
        self.prev_u = None

    def choose_model(self, x):
        # TODO: Implement procedure of choosing the best fitting model from self.models (by setting self.i)
        if self.prev_x is None or self.prev_u is None:
            return
        errors = []
        for model in self.models:
            x_pred = self.prev_x + self.Tp * model.x_dot(self.prev_x, self.prev_u)
            errors.append(np.linalg.norm(x - x_pred))
        self.i = int(np.argmin(errors))

    def calculate_control(self, x, q_r, q_r_dot, q_r_ddot):
        x = np.asarray(x)
        self.choose_model(x)
        q = x[:2]
        q_dot = x[2:]
        v = q_r_ddot + self.Kd @ (q_r_dot - q_dot) + self.Kp @ (q_r - q)
        M = self.models[self.i].M(x)
        C = self.models[self.i].C(x)
        u = M @ v[:, np.newaxis] + C @ q_dot[:, np.newaxis]
        self.prev_x = x.copy()
        self.prev_u = u.reshape(2).copy()
        return u
