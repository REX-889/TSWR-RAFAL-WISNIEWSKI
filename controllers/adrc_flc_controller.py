import numpy as np

from models.manipulator_model import ManiuplatorModel
from observers.eso import ESO
from .controller import Controller


class ADRFLController(Controller):
    def __init__(self, Tp, q0, Kp, Kd, p):
        self.model = ManiuplatorModel(Tp)
        self.Kp = np.diag([25., 25.]) if np.any(Kp == None) else Kp
        self.Kd = np.diag([10., 10.]) if np.any(Kd == None) else Kd
        p = np.array([30., 30.]) if np.any(p == None) else np.asarray(p)
        p = np.abs(p)
        self.L = np.array([
            [3. * p[0], 0.],
            [0., 3. * p[1]],
            [3. * p[0] ** 2, 0.],
            [0., 3. * p[1] ** 2],
            [p[0] ** 3, 0.],
            [0., p[1] ** 3],
        ])
        W = np.array([[1., 0., 0., 0., 0., 0.], [0., 1., 0., 0., 0., 0.]])
        A = np.zeros((6, 6))
        B = np.zeros((6, 2))
        self.eso = ESO(A, B, W, self.L, q0, Tp)
        self.update_params(q0[:2], q0[2:])

    def update_params(self, q, q_dot):
        ### TODO Implement procedure to set eso.A and eso.B
        x = np.concatenate([q, q_dot])
        invM = np.linalg.inv(self.model.M(x))
        C = self.model.C(x)
        self.eso.A = np.block([
            [np.zeros((2, 2)), np.eye(2), np.zeros((2, 2))],
            [np.zeros((2, 2)), -invM @ C, np.eye(2)],
            [np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))],
        ])
        self.eso.B = np.vstack([np.zeros((2, 2)), invM, np.zeros((2, 2))])

    def calculate_control(self, x, q_d, q_d_dot, q_d_ddot):
        ### TODO implement centralized ADRFLC
        z = self.eso.get_state()
        q_hat = z[:2]
        q_dot_hat = z[2:4]
        f_hat = z[4:6]
        x_hat = np.concatenate([q_hat, q_dot_hat])
        self.update_params(q_hat, q_dot_hat)
        v = q_d_ddot + self.Kd @ (q_d_dot - q_dot_hat) + self.Kp @ (q_d - q_hat)
        u = self.model.M(x_hat) @ (v - f_hat)[:, np.newaxis] + self.model.C(x_hat) @ q_dot_hat[:, np.newaxis]
        self.eso.update(x[:2], u.reshape(2))
        return u
