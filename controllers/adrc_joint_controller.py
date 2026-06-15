import numpy as np
from observers.eso import ESO
from .controller import Controller


class ADRCJointController(Controller):
    def __init__(self, b, kp, kd, p, q0, Tp):
        self.b = 1.0 if b is None else b
        self.kp = 25.0 if kp is None else kp
        self.kd = 10.0 if kd is None else kd
        p = 30.0 if p is None else abs(p)

        A = np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        B = np.array([[0.], [self.b], [0.]])
        L = np.array([[3. * p], [3. * p ** 2], [p ** 3]])
        W = np.array([[1., 0., 0.]])
        self.eso = ESO(A, B, W, L, q0, Tp)

    def set_b(self, b):
        ### TODO update self.b and B in ESO
        self.b = b
        self.eso.set_B(np.array([[0.], [self.b], [0.]]))

    def calculate_control(self, x, q_d, q_d_dot, q_d_ddot):
        ### TODO implement ADRC
        z = self.eso.get_state()
        v = q_d_ddot + self.kd * (q_d_dot - z[1]) + self.kp * (q_d - z[0])
        u = (v - z[2]) / self.b
        self.eso.update([x[0]], [u])
        return u
